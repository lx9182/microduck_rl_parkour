"""Webster - one-step front somersault on flat ground, trained by reference tracking.

Where the numbers come from
---------------------------
This is the first version of this trick that physics actually allows end to end,
and every constant below is measured rather than chosen:

* **g = 2.0.** At 9.81 a standing jump gives 0.26 s of air, and the duck can only
  generate ~6.4 rad/s of roll from a standing plant, so a 360 deg somersault does
  not fit (measured: 254 deg, then 189 deg once the ledge was removed). Lowering
  gravity is the only lever left, because lowering it slows the rotation by the
  same factor as it lengthens the flight. At 2.0 the air time is 1.4 s.
* **No ledge, no run-up.** The whole motion is on flat ground: a staggered
  crouch, a jump, 375 deg, a two-foot landing, and a held stand.
* **The reference** is a 2.6 s open-loop trajectory (130 frames at 50 Hz), found
  by a CEM search over 10 x 14 servo keyframes at ``--axis pitch --gravity 2.0``.
  It is open-loop, i.e. a fixed string of servo targets - the policy's job is to
  make it robust.

Servo models
------------
This task was developed before the repo defaulted to metal-gear XL330-M288-T on
five joints, so the reference and the published rollouts were produced with
``MICRODUCK_PLASTIC_GEARS=1`` (all-plastic servos). The reference itself is
gear-agnostic; only the servo model in the sim differs, and metal-gear policies
run on all-plastic robots, so training on the default mix is fine.

What the reference is, and is not
---------------------------------
It contains the trick, not a gait. The "step" is a staggered stance held from the
first frame, not a stepping cycle: a 10-keyframe spline cannot represent a ~5 Hz
leg cycle (it aliases into standing), which is why the earlier run-up attempts
failed. For a one-step Webster that is functionally right and reads correctly on
camera; it is not a walking approach.
"""

from __future__ import annotations

import os
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_sideflip_env_cfg import (
    STAND_Z,
    make_microduck_sideflip_env_cfg,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg

# ---- The one physical choice -------------------------------------------------
# 0.20 g. Needed because the somersault rate the duck can generate from a
# standing plant (~6.4 rad/s) only fits a turn if the flight is ~1 s long.
WEBSTER_GRAVITY = 2.0

# ---- Reference ------------------------------------------------------------
# Shipped with the package so a fresh clone only needs `uv sync` before training.
_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "webster"
DEFAULT_REFERENCE = str(_ASSET_DIR / "webster_reference.npz")
MOTION_FILE = os.environ.get("MICRODUCK_WEBSTER_REFERENCE", DEFAULT_REFERENCE)

# The reference is a 130-frame (2.6 s at 50 Hz) open-loop trajectory: a staggered
# crouch, a jump, a 375 deg somersault, a two-foot landing, then a held stand.
# ``webster_params.pt`` holds the 10 x 14 servo keyframes the trajectory was
# recorded from (used by the action-imitation reward).
#
# The tail (from 1.0 s) was REPAIRED: holding the raw open-loop command does not
# settle, it rocks with a ~0.6 s period between 6 deg / 0.089 m and 39 deg /
# 0.065 m, and training against it teaches the policy the average of that rock
# (measured: a 402 deg somersault that then sags to 46 deg). The shipped tail
# blends into the neutral stand instead. Only frames >= 1.0 s differ.

# ---- Tracking reward stds --------------------------------------------------
# std = the error still worth caring about. Tuned by measuring how much of the
# reward a "do nothing" policy captures; above ~35% it becomes the optimum.
TRACK_STD_JOINT_POS = 0.25
TRACK_STD_JOINT_VEL = 1.2
TRACK_STD_ROOT_POS = 0.04
TRACK_STD_ROOT_ORI = 0.30
TRACK_STD_ROOT_LIN_VEL = 0.15
TRACK_STD_ROOT_ANG_VEL = 2.0

SETTLE_AFTER_REFERENCE_S = 0.60

# ---- Action imitation ------------------------------------------------------
# The open-loop trajectory the reference was recorded from: 10 keyframes x 14
# servos, Catmull-Rom, 2.6 s. These are the 140 numbers that produce the verified
# 375 deg somersault, and the policy is now told what to output at each phase.
WEBSTER_PARAMS = os.environ.get(
    "MICRODUCK_WEBSTER_PARAMS", str(_ASSET_DIR / "webster_params.pt")
)
# FALLBACK ONLY: the params file stores its own keyframe times and duration, and
# sideflip_track_action uses those when present. After the reference is re-timed
# (a held-stand prefix shifts every keyframe and the duration) a stale tuple here
# would silently evaluate the spline at the wrong phase.
WEBSTER_KEYFRAME_FRACS = (0.00, 0.03, 0.07, 0.12, 0.18, 0.25, 0.36, 0.50, 0.68, 1.00)
WEBSTER_DURATION = 2.60
# std 0.50: a policy holding the default pose scores 0.025 on this term (2.5% of
# the reward, so it cannot be farmed by standing) while keeping a real gradient -
# the pose Gaussians score 1e-11 with a 1e9 times smaller gradient at the same
# distance, which is why 2000 iterations never attempted the flip.
TRACK_STD_ACTION = 0.50


def _reference_length_s(motion_file: str, fallback: float = 2.60) -> float:
    try:
        import numpy as np

        data = np.load(motion_file)
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        return float(np.asarray(data["joint_pos"]).shape[0]) / fps
    except Exception:
        return fallback


def _reference_hold_s(motion_file: str, fallback: float = 0.0) -> float:
    """Trigger pause declared by the reference, in seconds (0 if none)."""
    try:
        import numpy as np

        data = np.load(motion_file)
        if "hold_frames" not in data.files:
            return fallback
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        return float(np.asarray(data["hold_frames"]).reshape(-1)[0]) / fps
    except Exception:
        return fallback


def make_microduck_webster_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Webster on flat ground at reduced gravity, trained by reference tracking."""
    cfg = make_microduck_sideflip_env_cfg(play=play)

    cfg.sim.mujoco.gravity = (0.0, 0.0, -WEBSTER_GRAVITY)

    # Flat ground: no ledge, no drop, no edge to time.
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # Standing spawn at the tile origin. No injected velocity: a standing duck
    # given vx is a FALLING duck, and that measured as a 40% loss of jump height.
    term = cfg.events["set_sideflip_state"]
    term.params.update(
        {
            "stand_prob": 1.0,
            "launch_prob": 0.0,
            "air_prob": 0.0,
            "land_prob": 0.0,
            "stand_z_min": STAND_Z + 0.002,
            "stand_z_max": STAND_Z + 0.010,
            "stand_tilt_max": 0.0,
            "forward_vel_range": (0.0, 0.0),
            "yaw_range": (0.0, 0.0),
            "spawn_at_env_origin": True,
        }
    )

    # Reference TARGET in the unused command slots (61D layout unchanged).
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.sideflip_target_command_head,
            params={"motion_file": MOTION_FILE},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.sideflip_target_command,
            params={"motion_file": MOTION_FILE},
        )

    # ---- Reverse-curriculum spawn: start some episodes mid-flip --------------------
    # Without this the policy only ever experiences standing, and 2000 iterations
    # of the ledge task (same machinery) proved it does not explore into the air.
    # prob 0.5 keeps half the episodes starting from the full standing pose.
    # Override for demos/recording: MICRODUCK_WEBSTER_REVERSE_PROB=0 gives every
    # episode the full standing start, so the viewer does not show the half of
    # the envs that spawn on the tail of the motion.
    _reverse_prob = float(os.environ.get("MICRODUCK_WEBSTER_REVERSE_PROB", "0.5"))
    cfg.events["track_reverse_spawn"] = EventTermCfg(
        func=microduck_mdp.track_reverse_spawn,
        mode="reset",
        params={
            "motion_file": MOTION_FILE,
            "asset_cfg": SceneEntityCfg("robot"),
            "reverse_frac_range": (0.75, 1.00),
            "prob": _reverse_prob,
            # Flat ground: the platform guard collapses to "keep an inverted body
            # at least this high" so it does not spawn inside the floor.
            "platform_z": 0.0,
            "lip_x": 0.0,
            "inverted_clearance": 0.15,
        },
    )

    cfg.rewards = {
        "track_joint_pos": RewardTermCfg(
            func=microduck_mdp.sideflip_track_joint_pos,
            weight=1.0,
            params={
                "motion_file": MOTION_FILE,
                "std": TRACK_STD_JOINT_POS,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "track_joint_vel": RewardTermCfg(
            func=microduck_mdp.sideflip_track_joint_vel,
            weight=0.5,
            params={
                "motion_file": MOTION_FILE,
                "std": TRACK_STD_JOINT_VEL,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "track_root_pos": RewardTermCfg(
            func=microduck_mdp.sideflip_track_root_pos,
            weight=0.8,
            params={
                "motion_file": MOTION_FILE,
                "std": TRACK_STD_ROOT_POS,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "track_root_ori": RewardTermCfg(
            func=microduck_mdp.sideflip_track_root_ori,
            weight=1.0,
            params={
                "motion_file": MOTION_FILE,
                "std": TRACK_STD_ROOT_ORI,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "track_root_lin_vel": RewardTermCfg(
            func=microduck_mdp.sideflip_track_root_lin_vel,
            weight=0.5,
            params={
                "motion_file": MOTION_FILE,
                "std": TRACK_STD_ROOT_LIN_VEL,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "track_root_ang_vel": RewardTermCfg(
            func=microduck_mdp.sideflip_track_root_ang_vel,
            weight=0.5,
            params={
                "motion_file": MOTION_FILE,
                "std": TRACK_STD_ROOT_ANG_VEL,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        # Imitation of the measured open-loop action sequence. This is the term
        # that makes the flip discoverable at all: pose Gaussians go to zero and
        # flat when the error is large, so a standing policy had no gradient
        # toward the somersault.
        "track_action": RewardTermCfg(
            func=microduck_mdp.sideflip_track_action,
            weight=3.0,
            params={
                "params_file": WEBSTER_PARAMS,
                "keyframe_fracs": WEBSTER_KEYFRAME_FRACS,
                "duration": WEBSTER_DURATION,
                "std": TRACK_STD_ACTION,
                "motion_file": MOTION_FILE,
            },
        ),
        # Rotation progress: pays for accumulated AIRBORNE pitch, normalised by one
        # turn. This is the shaping that the old g=3.0 sideflip had and the pure
        # tracking stack lacked - a gradient that exists at 0 degrees.
        "rot_progress": RewardTermCfg(
            func=microduck_mdp.webster_rot_progress,
            weight=4.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        # Regularisers: mass, not weight. mjlab's action_rate_l2 sums over 14
        # joints, so -0.05 once logged -1.35 against a +0.84 task stack and PPO's
        # optimum became "do nothing".
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.005),
        "joint_limit": RewardTermCfg(
            func=mdp.joint_pos_limits,
            weight=-5.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        "self_collisions": RewardTermCfg(
            func=mdp.self_collision_cost,
            weight=-5.0,
            params={"sensor_name": "self_collision"},
        ),
    }

    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "nan_state": TerminationTermCfg(
            func=microduck_mdp.robot_state_is_nan,
            time_out=False,
            params={"sensor_names": ("feet_ground_contact", "robot_ground_contact")},
        ),
        # Toppled while grounded. Airborne inversion is the trick, not a fall -
        # the tilt-up flag in the reference reaches 180 deg.
        "fell_over": TerminationTermCfg(
            func=microduck_mdp.sideflip_fell_over,
            time_out=False,
            params={
                # 80 deg let the policy lie at 73 deg - just under the threshold -
                # and farm reward for 2.5 s (measured). The settled reference
                # stance leans 16-29 deg, so 55 still leaves room.
                "tilt_max_deg": 55.0,
                "robot_sensor_name": "robot_ground_contact",
            },
        ),
        # Hard gate: an episode that starts before the reference's takeoff must
        # be airborne by the reference's apex. Without it a static pose is a
        # complete solution - measured, the policy parked at 50.3 deg of tilt
        # (4.7 deg under the fell_over guard) and collected every reward term's
        # standing-still share for 3 s, never jumping once in 49 M steps.
        "no_takeoff": TerminationTermCfg(
            func=microduck_mdp.webster_require_takeoff,
            time_out=False,
            params={"motion_file": MOTION_FILE},
        ),
    }

    # ---- Curriculum: walk the mid-motion spawn backwards -------------------------
    cfg.curriculum = {
        # Reverse curriculum: start some episodes part-way through the motion, then
        # walk the start point backwards to the standing start. Without it the
        # policy only ever sees "stand, crouch, jump" from the beginning, and the
        # last mile of the somersault gets no on-policy data.
        "track_reverse_spawn": CurriculumTermCfg(
            func=microduck_mdp.event_param_curriculum,
            params={
                "event_name": "track_reverse_spawn",
                "param_stages": [
                    {"step": 0, "params": {"reverse_frac_range": (0.75, 1.00)}},
                    {"step": 500 * 24, "params": {"reverse_frac_range": (0.55, 0.90)}},
                    {"step": 1000 * 24, "params": {"reverse_frac_range": (0.30, 0.70)}},
                    {"step": 1500 * 24, "params": {"reverse_frac_range": (0.00, 0.40)}},
                ],
            },
        ),
    }
    cfg.metrics = {}
    cfg.episode_length_s = (
        _reference_length_s(MOTION_FILE)
        + _reference_hold_s(MOTION_FILE)
        + SETTLE_AFTER_REFERENCE_S
    )

    return cfg


MicroduckWebsterRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,  # normalizer MUST be baked into ONNX by export.py
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=None,  # a somersault is asymmetric by construction
    ),
    wandb_project="mjlab_microduck",
    experiment_name="microduck_webster",
    run_name="microduck_webster",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=8_000,
)
