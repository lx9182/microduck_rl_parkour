"""Invariants for the flat-ground Webster task.

CPU-only. These lock the two things the 12 failed runs taught us:

1. ``no_takeoff`` exists and computes what the docstring says - a policy that
   never leaves the ground must lose the episode, and a reverse-curriculum
   spawn that is already airborne must not be punished for not jumping again.
2. The gate asks for a rise the measured jump can actually deliver, but more
   than a shuffle - a gate nobody can pass is the same failure as no gate.
"""

import math

import numpy as np
import torch

import mjlab_microduck.tasks  # noqa: F401  (populates the registry)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_webster_env_cfg import (
    MOTION_FILE,
    WEBSTER_GRAVITY,
    make_microduck_webster_env_cfg,
)

# Measured standing jump: 1.25 m/s of launch velocity -> 8 cm of rise at g=9.81.
# The task runs at 0.20 g, so the same servo effort rises more, but the gate is
# written against the *reference*, not against that number.
MEASURED_JUMP_RISE = 0.08


def _reference():
    data = np.load(MOTION_FILE)
    return data["body_pos_w"][:, 0, 2].astype(np.float64)


class _Data:
    def __init__(self, z):
        self.root_link_pos_w = z


class _Robot:
    def __init__(self, z):
        self.data = _Data(z)


class _Scene(dict):
    num_envs = 1


class _FakeEnv:
    """Just enough of ManagerBasedRlEnv for the reference-space helpers."""

    def __init__(self, z, step=30, frame0=0):
        self.device = "cpu"
        self.num_envs = 1
        self.scene = _Scene(robot=_Robot(torch.tensor([[0.0, 0.0, z]])))
        self.scene.num_envs = 1
        self.episode_length_buf = torch.tensor([step], dtype=torch.long)
        self._track_frame0 = torch.tensor([frame0], dtype=torch.long)


def test_gravity_is_the_reduced_demo_value():
    """g=2.0 is a demo lever, not physics. If this changes, every flight budget
    in the docstring (and the measured 375 deg) is stale."""
    cfg = make_microduck_webster_env_cfg(play=True)
    assert cfg.sim.mujoco.gravity == (0.0, 0.0, -WEBSTER_GRAVITY)


def test_no_takeoff_is_registered_in_both_modes():
    for play in (False, True):
        cfg = make_microduck_webster_env_cfg(play=play)
        assert "no_takeoff" in cfg.terminations, play
        assert cfg.terminations["no_takeoff"].params["motion_file"] == MOTION_FILE


def test_gate_asks_for_a_real_but_reachable_jump():
    """The apex requirement must sit between "a shuffle" and "the measured jump"."""
    z = _reference()
    z0 = float(z[0])
    apex_z = float(z.max())
    required_rise = apex_z - microduck_mdp._WEBSTER_LIFT_DEFICIT - z0
    assert 0.04 <= required_rise <= MEASURED_JUMP_RISE, required_rise


def test_gate_kills_a_policy_that_never_leaves_the_ground():
    # 30 steps after spawn is past the reference apex (frame 25).
    z_ref_at = float(_reference()[29])
    env = _FakeEnv(z=0.118, step=30)
    fired = microduck_mdp.webster_require_takeoff(env, MOTION_FILE)
    assert bool(fired[0]), z_ref_at
    # ... and the same state one centimetre above the threshold does not fire.
    env = _FakeEnv(z=z_ref_at - microduck_mdp._WEBSTER_LIFT_DEFICIT + 0.01, step=30)
    assert not bool(microduck_mdp.webster_require_takeoff(env, MOTION_FILE)[0])


def test_gate_is_satisfied_by_an_actual_jump():
    env = _FakeEnv(z=0.20, step=30)  # 8 cm above standing, like the measured jump
    assert not bool(microduck_mdp.webster_require_takeoff(env, MOTION_FILE)[0])


def test_gate_does_not_punish_mid_air_reverse_spawns():
    """A spawn after the reference's takeoff is already committed to the flight."""
    z = _reference()
    airborne = (z > z[0] + 0.02).nonzero()[0]
    takeoff = int(airborne[0])
    env = _FakeEnv(z=0.118, step=5, frame0=takeoff + 10)
    assert not bool(microduck_mdp.webster_require_takeoff(env, MOTION_FILE)[0])


def test_fell_over_threshold_clears_the_settled_stance():
    """55 deg must not clip the landing; the settled reference leans <= 19 deg."""
    data = np.load(MOTION_FILE)
    q = data["body_quat_w"][:, 0, :].astype(np.float64)
    up = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    settled = np.degrees(np.arccos(np.clip(up[80:], -1.0, 1.0)))  # post-landing tail only
    tilt_max = make_microduck_webster_env_cfg(play=True).terminations["fell_over"].params[
        "tilt_max_deg"
    ]
    assert settled.max() < tilt_max - 20.0, (float(settled.max()), tilt_max)
    assert math.degrees(math.acos(1.0 - 2.0 * (q[0, 1] ** 2 + q[0, 2] ** 2))) < 1.0


def test_reference_tail_is_the_stable_stand():
    """The footage reference rocked (6 deg <-> 39 deg) and the policy learned the
    average. The training reference's tail must be a genuinely static pose: the
    same one the env spawns in (joint offsets 0, identity yaw, STAND height)."""
    data = np.load(MOTION_FILE)
    q = data["joint_pos"]
    z = data["body_pos_w"][:, 0, 2]
    quat = data["body_quat_w"][:, 0, :]
    tail = slice(-20, None)
    assert np.abs(q[tail]).max() < 1e-3, float(np.abs(q[tail]).max())
    tail_up = 1.0 - 2.0 * (quat[tail, 1] ** 2 + quat[tail, 2] ** 2)
    assert np.degrees(np.arccos(np.clip(tail_up, -1.0, 1.0))).max() < 1.0, "the tail must not lean"
    assert abs(float(z[tail].mean()) - float(z[0])) < 2e-3
    assert float(z[tail].std()) < 1e-4, "a rocking tail is not a target"


def test_patch_did_not_touch_the_trick():
    """Only the tail may change: the flight must still be a full somersault."""
    z = _reference()
    apex = int(z.argmax())
    assert apex < 30, apex  # the motion starts at frame 0; the hold is metadata
    assert 0.22 < float(z[apex]) < 0.25, float(z[apex])
    assert float(z[apex]) - float(z[0]) > microduck_mdp._WEBSTER_LIFT_DEFICIT + 0.05


def test_imitation_tail_commands_the_stand():
    """The open-loop keyframes must stop commanding the crouch, or the imitation
    term fights the pose term over the last second."""
    import mjlab_microduck.tasks.microduck_webster_env_cfg as cfg_mod

    saved = torch.load(cfg_mod.WEBSTER_PARAMS, map_location="cpu", weights_only=False)
    A = torch.as_tensor(saved["params"])
    assert float(A[-1].abs().max()) < 1e-3, "last keyframe must be the stand"
    assert float(A[3].abs().max()) > 0.5, "the flight keyframes must be untouched"


def test_reference_starts_from_the_spawn_stand():
    """Frame 0 must be exactly the pose the env spawns in, or the first reward is
    paid for a mismatch the policy cannot avoid.

    There is deliberately NO trigger pause in the shipped reference: a 1.2 s
    unpaid stand before the motion was tried twice and destroyed the somersault
    (the stand is not a static equilibrium at g=2.0, so waiting is itself a skill
    that needs reward, and an unpaid one loses to a cheap wobble).
    """
    data = np.load(MOTION_FILE)
    assert "hold_frames" in data.files
    assert int(np.asarray(data["hold_frames"]).reshape(-1)[0]) == 0
    q = data["joint_pos"]
    z = data["body_pos_w"][:, 0, 2]
    quat = data["body_quat_w"][:, 0, :]
    assert np.abs(q[0]).max() < 1e-3
    up = 1.0 - 2.0 * (quat[0, 1] ** 2 + quat[0, 2] ** 2)
    assert np.degrees(np.arccos(np.clip(up, -1.0, 1.0))) < 1.0
    assert abs(float(z[0]) - 0.1185) < 2e-3


def test_imitation_timeline_matches_the_reference():
    """The keyframe times must come from the file, not a stale cfg tuple: after
    re-timing, a mismatch evaluates the spline at the wrong phase silently."""
    import mjlab_microduck.tasks.microduck_webster_env_cfg as cfg_mod

    data = np.load(cfg_mod.MOTION_FILE)
    dur = data["joint_pos"].shape[0] / float(np.asarray(data["fps"]).reshape(-1)[0])
    saved = torch.load(cfg_mod.WEBSTER_PARAMS, map_location="cpu", weights_only=False)
    assert abs(float(saved["duration"]) - dur) < 1e-6, (saved["duration"], dur)
    assert len(saved["keyframe_fracs"]) == saved["params"].shape[0]
    assert float(saved["keyframe_fracs"][-1]) == 1.0


def test_episode_covers_the_motion_and_a_settle():
    import mjlab_microduck.tasks.microduck_webster_env_cfg as cfg_mod

    data = np.load(cfg_mod.MOTION_FILE)
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    dur = data["joint_pos"].shape[0] / fps
    hold = float(np.asarray(data["hold_frames"]).reshape(-1)[0]) / fps
    cfg = cfg_mod.make_microduck_webster_env_cfg(play=True)
    assert abs(cfg.episode_length_s - (dur + hold + cfg_mod.SETTLE_AFTER_REFERENCE_S)) < 1e-6
    assert dur > 2.5 and hold == 0.0


def test_reference_yaw_is_continuous_through_the_settle():
    """The stand's yaw is the reference's own first-frame yaw (-164.6 deg on this
    model, the trunk carries a yaw offset). Forcing the quaternion identity in
    the tail asked the duck to spin 165 deg while standing up - invisible to a
    tilt-only check, which is why this asserts the yaw itself."""
    data = np.load(MOTION_FILE)
    q = data["body_quat_w"][:, 0, :].astype(np.float64)

    def yaw(v):
        w, x, y, z = (float(t) for t in v)
        return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    y0 = yaw(q[0])
    assert abs(y0) > 90.0, "this model's stand is yawed; if it changed, re-check"
    tail = [yaw(q[i]) for i in range(-40, 0)]
    assert max(abs(y - y0) for y in tail) < 2.0, (y0, tail[-1])
    assert abs(yaw(q[-1]) - y0) < 2.0, (y0, yaw(q[-1]))
