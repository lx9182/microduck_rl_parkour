"""Microduck sideflip — run, jump, full barrel flip, land on feet, balance.

NOTE: this module is also the shared BASE for the Webster task
(``microduck_webster_env_cfg`` builds on ``make_microduck_sideflip_env_cfg`` for
the robot, DR, observations and commands). The sideflip task itself is not
registered any more — only ``Mjlab-Webster-Flat-MicroDuck`` is.

Episodic policy: the robot starts standing (or partway through the maneuver
via the reverse curriculum), RUNS forward several steps, launches into a
vertical jump, rotates a full 2π about its body forward (x) axis while
airborne, lands back on its feet and stays there. Triggered at deployment by a
policy switch, like the roulade / sit-stand: no phase clock, no reference
motion.

Why a separate env at reduced gravity
-------------------------------------
A full 2π flip must fit inside the flight phase, so the flight time is the
binding constraint: one turn needs  ω = 2π / T  with  T = 2·vz/g (ballistic),
i.e.  g = vz·ω/π. Measured on this model (scripts/probe_sideflip.py): the legs
push off at 0.13–0.26 m/s, and a run-up + planted foot converts forward
momentum into ~0.7–1.6 rad/s of body spin. At 9.81 m/s² that push buys a 53 ms
flight, so one turn would need ~118 rad/s — no run-up can buy that, because the
run-up supplies rotation, not air time.
Gravity is therefore traded against the run-up, and the trade was settled
empirically: at 2.0 m/s² a STANDING duck already flipped (viewer, model_3000)
and then kept flipping (5–6 in a row), i.e. the flight was so long that the
approach was unnecessary — the "cheat" this task exists to avoid. At
``SIDEFLIP_GRAVITY = 3.0`` (0.31 g) the flight is 0.23–0.33 s and one turn needs
~19–27 rad/s of takeoff spin, roughly double, so the rotation has to be bought
on the ground by an actual approach. 9.81 remains out of reach (a >50 rad/s
takeoff at this leg length), and pretending otherwise would just produce a
policy that fails on hardware.

The reward stack is built around actual flight:
  • RUN-UP (state gate): forward displacement while grounded must reach
    ``RUNUP_DISTANCE_MIN`` (15 cm) before takeoff, and the potential caps at
    ``RUNUP_DISTANCE_TARGET`` (30 cm ≈ 4–5 steps). Progress and landing rewards
    are both multiplied by the latch, so an in-place jump cannot farm the stack.
  • UPRIGHT RUN (state gate, mandatory): the run-up potential is paid on the
    forward distance accumulated only while the trunk is near standing height,
    and a takeoff below the takeoff gate earns no flip credit and no plant
    bonus. Measured at iteration 3500, the policy ran at 0.066 m trunk height
    against ``STAND_Z`` = 0.117 m — a permanent 5 cm squat whose jump cannot be
    the maneuver. The posture term is a GATE on a potential, not an additive
    tax, so crouched running is merely worthless rather than worse than
    standing still (a tax on the only available motion makes "do nothing" win).
    A grounded trunk-posture tax was added later, but only as a curriculated
    top-up that stays cheaper per second than upright running earns.
    The window is a curriculum (``POSTURE_Z_STAGES``): it starts 1.4 cm above
    the measured squat and pays full credit at each stage's own height, because
    2500 iterations at the final window moved the run height by 0.000 m.
  • PLANT BRIDGE (one-shot, the largest single term): the first takeoff that
    follows a real 15 cm of ground travel pays ``PLANT_WEIGHT``. Without it the
    two halves of the maneuver are learned separately and never joined — the
    g = 3 viewer showed a duck that either hopped from standstill or ran until
    the episode ended, because running pays every step while a jump that does
    not complete a flip pays nothing. It pays whether or not the flip lands, so
    it can be learned before the flip is.
  • PIVOT WIND-UP (bounded credit): the ground only offers friction and
    differential leg force, so the spin has to be built by rolling the trunk
    over the planted foot during the approach. ``sideflip_windup`` pays up to
    ``WINDUP_CAP_RAD`` of grounded roll, one-shot and ramped in over the first
    10 cm of approach, to give that pivot a gradient from the first step.
  • FLIGHT (state gate): rotation is credited ONLY while the feet are off the
    ground, one air phase at a time, and only while the body's forward axis
    stays horizontal. A somersault / shoulder roll is rejected by the purity
    gate, and chained bounces cannot accumulate a flip.
  • TOUCHDOWN (state gate): landing rewards require a feet-first touchdown
    after the current air phase's rotation frontier passed the completion
    gate. Non-foot ground contact is a crash; so is being grounded while
    tilted past 75° (a slow topple otherwise coasts to the timeout).
  • BALANCE (state gate): after the flip has landed, ``sideflip_settle`` pays
    one-shot for a still upright stance (0.4 s hold), ``sideflip_landing_spin``
    charges the residual roll that would carry the duck into another
    revolution, and ``sideflip_rejump`` charges a second takeoff — flipping
    twice is not the maneuver, and it used to be free.
  • POSTURE (grounded only, and now priced to matter): ``sideflip_trunk_posture``
    charges the normalised shortfall of the trunk below ``STAND_Z`` and
    ``sideflip_head_posture`` charges head pitch away from HOME. The head is
    ~38% of the body mass and the trunk sits in a squat without them; at the
    original -0.08 weight the head term was worth ~1% of the task stack and the
    viewer showed a bowed run and a head thrown back on landing. The trunk term
    is what makes the squat actively bad rather than merely unpaid. Both taxes
    ramp in (``trunk_posture_weight`` / ``head_posture_weight`` curricula): the
    first attempt at full weight cut the run by 60% in 400 iterations because
    the tax was active before the skill existed, which is the attempt-tax trap.
    ``sideflip_head_heading`` prices head YAW/ROLL in every phase (a barrel roll
    never needs them; model_5750 held 2.43 rad, i.e. facing backwards) and
    ``sideflip_run_straightness`` prices grounded trunk yaw/pitch rate, because
    the plant has to arrive pointing straight or the roll goes diagonal.

Reward structure mirrors the roulade (see its cfg docstring and the roulade /
sideflip sections of mdp.py): one dense progress signal, completion-gated
landing annuities, one-shot bounded run-up/launch/settle potentials, and
regularisers introduced on a curriculum so they cannot suppress discovery.

DR / obs / delays mirror the standup env (velocity sim2real parity). The
61D actor layout is unchanged for runtime hot-swap; the head/body command
slots are zero-padded and the twist command is kept near zero.

``STAND_Z`` and the standing spawn range are MEASURED, not inherited
(scripts/probe_sideflip.py: HOME ctrl held 3 s at SIDEFLIP_GRAVITY from reset).
Re-measured at 2.0 m/s² (16 envs): settled trunk z = 0.1166 m, tilt 1.2° mean /
2.2° max, 16/16 upright, 0/16 non-foot ground contact — the pose is
position-controlled, so gravity moves it by sub-mm. Note that mjlab's
``gravity_vec_w`` is a fixed (0,0,-1), so the projected-gravity observation is
identical at any gravity: ONNX/runtime parity is unaffected by this env running
at a reduced gravity.
"""

import math
from copy import deepcopy

# Symmetry — a sideflip has a fixed chirality (about body +x). Mirror loss
# would fight it, so it stays OFF.
ENABLE_SYMMETRY = False

# ── Gravity ───────────────────────────────────────────────────────────────────
# The binding constraint is not "can it turn fast" but "how long is it in the
# air": one turn needs  ω·T = 2π  with  T = 2·vz/g, i.e.  g = vz·ω/π.
#
# 2.0 m/s² was deliberately the top of the band that looked testable on paper,
# and the run settled it empirically: at 2.0 a STANDING duck already flips
# (viewer, model_3000) — the flight is long enough that no run-up is needed,
# which is exactly the "cheat" this task is supposed to avoid. It also kept
# flipping after landing (5–6 in a row), i.e. gravity was too forgiving in both
# directions.
#
# 3.0 m/s² (0.31 g) raises the bar to ~19–27 rad/s of takeoff spin (from ~12 at
# 2.0) — roughly double — so the rotation now has to be bought by an approach,
# and the flight is short enough (0.23–0.33 s) that the landing has to be
# managed. It is still far from 9.81, where the same jump buys ~0.1 s and one
# turn would need >50 rad/s on this leg length: that is not reachable, not even
# with a run.
SIDEFLIP_GRAVITY = 3.0

# ── Domain randomisation (matched to standup/velocity for sim2real parity) ───
ENABLE_COM_RANDOMIZATION             = True
ENABLE_HEAD_COM_RANDOMIZATION        = True
ENABLE_KP_RANDOMIZATION              = False  # match velocity (OFF)
ENABLE_KD_RANDOMIZATION              = False  # match velocity (OFF)
ENABLE_MASS_INERTIA_RANDOMIZATION    = True
ENABLE_JOINT_FRICTION_RANDOMIZATION  = True
ENABLE_ARMATURE_RANDOMIZATION        = True
ENABLE_VELOCITY_PUSHES               = False  # a push mid-flight is incoherent
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS                  = True

# ── Ranges (matched to the standup env) ───────────────────────────────────────
COM_RANDOMIZATION_RANGE             = 0.003   # ramped to 0.015 via curriculum
HEAD_COM_RANDOMIZATION_RANGE        = 0.003   # ramped to 0.01 via curriculum
MASS_INERTIA_RANDOMIZATION_RANGE    = (0.95, 1.05)
ARMATURE_RANDOMIZATION_RANGE        = (0.9, 1.1)
JOINT_FRICTION_RANDOMIZATION_RANGE  = (0.9, 1.1)
ENCODER_BIAS_RANGE                  = (-0.015, 0.015)
KP_RANDOMIZATION_RANGE              = (0.85, 1.15)  # unused (kp DR off)
KD_RANDOMIZATION_RANGE              = (0.9, 1.1)    # unused (kd DR off)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0

# Episode: run-up ~1 s (4–6 steps) + flight ~0.25–0.35 s + settle ~0.5 s + slack.
# 4 s keeps a stuck episode cheap while still fitting a retry after a partial
# landing.
EPISODE_LENGTH_S = 4.0

# Measured standing trunk height at SIDEFLIP_GRAVITY (probe, 4 envs, 3 s settle
# on HOME ctrl): mean 0.1168 m, spread ~0.1 mm. The standup lesson is that a
# 5 mm-wrong target turns the goal into an impossible one — this is measured.
STAND_Z = 0.117
# Spawn just above the settled height so fresh episodes start in contact rather
# than dropping onto the floor (a drop at reset would trip the crash sensor).
STAND_Z_RANGE = (0.118, 0.126)

# ── Run-up ────────────────────────────────────────────────────────────────────
# This is the skill now. 0.30 m is 4–5 microduck steps: long enough that the
# viewer shows a RUN, short enough that the jump, the flip and the landing still
# fit inside the 4 s episode (at 0.40 m the policy spent ~3.4 s of every episode
# just travelling). MIN is the hard latch on every flip reward (an in-place hop
# earns nothing), TARGET is the one-shot potential cap.
RUNUP_DISTANCE_MIN    = 0.15
RUNUP_DISTANCE_TARGET = 0.30
# Run-up weight: the approach is the gradient that teaches the duck to move at
# all, but it is NOT the thing that should be maximised — see PLANT_WEIGHT. At
# 10.0 the policy optimised "keep travelling" and never committed to the jump.
RUNUP_WEIGHT = 4.0

# ── Upright running (mandatory) ──────────────────────────────────────────────
# The g = 3 policy ran in a permanent crouch: measured trunk height while
# running was 0.066 m against STAND_Z = 0.117 m — a 5 cm squat ("chạy ngồi").
# A squatting run has a low CoM, so its jump and flip are not the maneuver and
# cannot transfer. Two hard requirements replace the crouch:
#   1. the run-up potential is paid on forward distance accumulated ONLY while
#      the trunk is near standing height (RUN_Z_LO..RUN_Z_HI, smoothstep), so a
#      crouched run earns ~nothing — the gate is multiplicative, not a tax, so
#      "stand still" does not become the better option;
#   2. a takeoff below TAKEOFF_Z_MIN earns NO flip credit and NO plant bonus,
#      so the duck literally cannot jump out of a squat.
# RUN_Z_HI sits just below STAND_Z so the natural bob of a gait is not taxed;
# RUN_Z_LO is a deep squat (zero credit). TAKEOFF_Z_MIN is measured against the
# push-off extension: the feet leave the ground when the legs are extended, so a
# real jump from an upright run clears it with margin, while a 0.066 m crouch
# cannot reach it even with a full push-off.
RUN_Z_LO      = 0.060
RUN_Z_HI      = 0.112
TAKEOFF_Z_MIN = 0.102

# The window above is the FINAL stage. It is applied through
# sideflip_posture_curriculum, which raises the ask in four reachable steps:
# asking for 0.112 m from a 0.066 m squat at iteration 0 is asking for a
# different gait, and 2500 iterations of it moved the run height by 0.000 m.
# Stage 0 asks for 1.4 cm (hi 0.080) and pays the FULL run-up potential at that
# height; each later stage asks ~1 cm more, and the takeoff gate tracks it so
# the flip cannot be earned from a posture that stage 0 accepted.
# step = iteration * 24 (NUM_STEPS_PER_ENV); the resume restarts the counter at
# 0, so these are iterations of the resumed run.
POSTURE_Z_STAGES = [
    {"step": 0,          "lo": 0.060, "hi": 0.080, "takeoff": 0.082},
    {"step": 1200 * 24,  "lo": 0.064, "hi": 0.092, "takeoff": 0.090},
    {"step": 2400 * 24,  "lo": 0.068, "hi": 0.102, "takeoff": 0.098},
    {"step": 3600 * 24,  "lo": 0.060, "hi": RUN_Z_HI, "takeoff": TAKEOFF_Z_MIN},
]

# Plant bridge: one-shot bonus the first time the duck leaves the ground after a
# real run (> RUNUP_DISTANCE_MIN of ground travel). This is what joins the two
# halves of the maneuver — it is the only reward that pays for the TRANSITION.
# Must outweigh the whole remaining run-up potential (4.0) by a wide margin, so
# committing to the jump always beats continuing to run; and it pays whether or
# not the flip completes, so it is learnable before the flip is.
PLANT_WEIGHT = 8.0

# Grounded trunk rise during the push-off that the launch potential pays for
# (bounded one-shot: crouch-then-extend, not repeated bobbing).
LAUNCH_RISE_TARGET = 0.03

# ── Ground wind-up credit ────────────────────────────────────────────────────
# Grounded roll is the raw material of the plant: sideflip_progress only pays
# airborne rotation, so this is what gives the pivot a gradient. Bounded and
# one-shot (see mdp._SIDEFLIP_WINDUP_CAP), and credited ONLY in the plant zone
# (mdp._SIDEFLIP_WINDUP_GATE_MIN/_RAMP): the approach must be straight and the
# lean starts with the planted foot. It used to ramp in over the FIRST 10 cm,
# which paid the duck to bank into the turn from the very first step.
# 50° → 65°: at 50° the whole turn still had to be bought in the air, and the
# duck landed as a topple (model_10000: 0/12 landed, end tilt 32-75°).
WINDUP_CAP_RAD        = math.radians(65.0)
WINDUP_CREDIT_WEIGHT  = 2.0

# ── Post-flip balance ────────────────────────────────────────────────────────
# TARGET: one-shot credit for holding a still, upright stance after a completed
# flip (see mdp.sideflip_settle). Positive weight.
SETTLE_TIME_S      = 0.40
SETTLE_WEIGHT      = 3.0
# REJUMP: a takeoff after the flip has already landed. Positive quantity →
# NEGATIVE weight. This is what stops the "flip 5–6 times in a row" behavior
# the viewer showed: a second hop earns no progress (the air phase is latched)
# but did not cost anything either.
REJUMP_WEIGHT      = -4.0
# LANDING SPIN: |roll rate| while grounded after the flip has landed. A 3 g flip
# arrives at 19–27 rad/s; if it is not shed before touchdown the duck keeps
# rolling into another revolution ("đáp đất vẫn còn đà"). Braking it is a real
# skill (extend the legs → bigger moment of inertia), so it is priced. Raised
# -0.05 → -0.08 → -0.4: at 4 rad/s of residual roll the first two were worth
# ~0.1–0.4 per second, invisible next to an 8.0 flip, and the viewer still saw
# the duck roll on through a second revolution.
LANDING_SPIN_WEIGHT = -0.4
# HEAD POSTURE: grounded head-pitch deviation from HOME (rad, summed over
# neck+head). The head is ~38% of the mass and hangs without this: the viewer
# showed a bowed head during the whole run and a head thrown back at rest. The
# per-step charge is weight * dev * dt, so -0.08 was worth ~0.05 per episode
# against an 8.0 flip (invisible) — that is why it never moved. -1.0 fixed the
# yaw half of the problem but not this one: model_10000 still measured 0.64 rad
# of pitch deviation (the joints park near their limits, where the stock
# dof_pos_limits never fires). -2.0 makes a bowed run cost ~1.3/s.
HEAD_POSTURE_WEIGHT = -2.0
# TRUNK POSTURE: normalised shortfall of the trunk below STAND_Z while grounded
# (0..1). Makes a squat actively bad instead of merely unpaid, so the only
# comfortable ground posture is tall — the viewer's "chạy loạng choạng" squat.
# Positive quantity → NEGATIVE weight.
TRUNK_POSTURE_WEIGHT = -1.5
POSTURE_SHORTFALL_MAX = 0.045
# HEAD HEADING: head yaw+roll deviation from HOME (rad, summed over servo 7/8).
# NOT grounded-gated — a barrel roll needs no head yaw in any phase. Measured
# model_5750 held 2.43 rad (139° of a 170° limit): the head was facing backwards
# for the whole episode. A 38%-of-mass head turned sideways is the yaw inertia
# the policy swings to balance (|yaw rate| 2.07 rad/s while running) and it puts
# the CoM off the roll axis, which is why the run-up flip stopped looking like
# the clean standing flip (0/16 landed). Positive quantity → NEGATIVE weight.
HEAD_HEADING_WEIGHT = -1.5
# RUN STRAIGHTNESS: grounded trunk yaw+pitch rate² (see sideflip_run_straightness).
# The plant has to arrive pointing straight or the barrel roll goes diagonal.
# Body-x is excluded on purpose — grounded roll is the pivot that buys the spin.
RUN_STRAIGHT_WEIGHT = -0.6

# Élan hook: standing spawns start with up to this forward velocity. Default
# 0 = true standstill, so the run-up reward must discover the 2–3 steps.
# Widen to e.g. (0.0, 0.15) later to train flips entered with momentum (a
# hand-off from a walking policy) without changing the rest of the recipe.
SIDEFLIP_FORWARD_VEL_RANGE = (0.0, 0.0)

# ── Landing gate (current air-phase rotation frontier, rad) ───────────────────
# 320° opens the gate, 352° saturates it: a landing 8° short still scores,
# a landing at ~180° never does.
LANDING_GATE_LO = math.radians(320.0)
LANDING_GATE_HI = math.radians(352.0)

# ── Reverse-curriculum spawn mix ─────────────────────────────────────────────
# Buckets: stand (full run-up), launch (just airborne), air (mid-flip), land
# (last mile). The STAND bucket is the task: run, plant, jump. Airborne buckets
# exist only so the frontier and the last mile keep getting on-policy data, and
# they are now a small minority (0.35) — at 0.55 they were teaching the policy
# that a flip is something you are *given* at spawn time, which is what the
# viewer showed.
SPAWN_STAND_PROB  = 0.65
SPAWN_LAUNCH_PROB = 0.12
SPAWN_AIR_PROB    = 0.15
SPAWN_LAND_PROB   = 0.08

# Airborne spawn geometry. Root = trunk_base origin, not the CoM: at 90–280°
# of roll the head/legs extend below it, so these z ranges sit deliberately
# high (see reset_sideflip_state).
#
# Flight-time budget at g = 3.0: T = 2·vz/g for a launch (0.23–0.33 s for the
# vz range below), and a mid-air spawn has t ≈ 0.25–0.37 s of fall left from
# z ≈ 0.16–0.26 m. One turn therefore needs ω ≈ 19–27 rad/s from a launch — the
# number the run-up has to supply.

# Launch: leaves the ground at vz 0.35–0.50 (a 2–4 cm hop at g = 3), so the
# flight is T = 0.23–0.33 s. One turn then needs ω = 2π/T = 19–27 rad/s.
LAUNCH_ROLL_RANGE  = (math.radians(-5.0), math.radians(25.0))
LAUNCH_Z_RANGE     = (0.14, 0.20)
LAUNCH_VZ_RANGE    = (0.35, 0.50)
# ω·T = 4.1–8.0 rad, i.e. 0.66–1.27 turns — bracketing one flip, not two. The
# upper end is deliberately below the 2π/T asymptote: a spawned 1.9-turn launch
# is exactly what "keeps flipping until it falls" looked like.
LAUNCH_OMEGA_RANGE = (18.0, 24.0)

# Mid-flip: ~0.3 s of flight left, so the earlier the spawn the faster it must
# already be turning to finish the turn.
AIR_ROLL_RANGE  = (math.radians(90.0), math.radians(270.0))
AIR_Z_RANGE     = (0.16, 0.26)
AIR_VZ_RANGE    = (-0.05, 0.20)
AIR_OMEGA_RANGE = (14.0, 22.0)

# Last-mile spawn: close to the ground, descending, and ~1 turn in. Needs only
# the residual 25–80° in the ~0.15–0.25 s left (ω ≈ 2–9 rad/s).
LAND_ROLL_RANGE  = (math.radians(280.0), math.radians(335.0))
LAND_Z_RANGE     = (0.11, 0.16)
LAND_VZ_RANGE    = (-0.25, 0.00)
LAND_OMEGA_RANGE = (4.0, 10.0)

# Tuck anchor: knees folded to the chest. Servo-index keyed; airborne spawns
# lerp HOME→tuck by a per-env factor. Mirrored left/right signs (the robot's
# left/right joint conventions are mirrored — see leg_symmetry_reward).
TUCK_OVERRIDES = {
    2:  -1.15,  # left  hip_pitch
    3:   1.25,  # left  knee
    4:   1.05,  # left  ankle
    11:  1.15,  # right hip_pitch
    12: -1.25,  # right knee
    13: -1.05,  # right ankle
}

_LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlModelCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import MICRODUCK_STANDUP_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import HEAD_BODY_NAMES
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG


def make_microduck_sideflip_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the Microduck sideflip environment configuration."""

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    # Whole-robot ground contact. The crash signal is computed as
    # `robot_ground & ~feet_ground` in sideflip_nonfoot_ground_contact: a
    # sideflip must leave and re-enter through the feet.
    #
    # WHY NOT a geom-level "not the feet" pattern: only two geoms in the
    # allcollisions model are named (`left_foot_collision`,
    # `right_foot_collision`) — the other 89 are anonymous, so a negative
    # geom regex cannot select the rest of the robot. And ContactMatch.exclude
    # filters the resolved NAME list, which for a subtree match is just
    # `trunk_base` (MuJoCo expands the subtree itself), so excluding the ankle
    # bodies there is a silent no-op. All-ground minus feet is the only
    # formulation that actually works on this model.
    robot_ground_cfg = ContactSensorCfg(
        name="robot_ground_contact",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    foot_frictions_geom_names = ("left_foot_collision", "right_foot_collision")

    # ── Base config ───────────────────────────────────────────────────────────
    cfg = make_velocity_env_cfg()

    cfg.scene.entities = {"robot": MICRODUCK_STANDUP_ROBOT_CFG}
    cfg.scene.sensors = (
        feet_ground_cfg,
        self_collision_cfg,
        robot_ground_cfg,
    )
    cfg.viewer.body_name = "trunk_base"

    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── Gravity ───────────────────────────────────────────────────────────────
    # Set at the MuJoCo model level so dynamics and sensor data agree. mjlab's
    # ``gravity_vec_w`` is a hard-coded (0,0,-1) regardless of sim gravity, so
    # the projected-gravity observation is bit-identical to the 9.81 robot —
    # the runtime observation contract is unaffected.
    cfg.sim.mujoco.gravity = (0.0, 0.0, -SIDEFLIP_GRAVITY)

    # ── Actions ───────────────────────────────────────────────────────────────
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── Rewards: drop walking-specific terms ──────────────────────────────────
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
    ]:
        if name in cfg.rewards:
            del cfg.rewards[name]

    # ── Rewards: sideflip task set ────────────────────────────────────────────
    # ONE dense task signal while airborne: paid increments of the per-air-
    # phase flip frontier. A full 2π pays weight × 1 over the flight, no matter
    # the speed or path; camping / bouncing / somersaulting pays 0.
    # max_paid_rate is the frontier rate the credit is allowed to keep up with.
    # It must sit ABOVE the rotation the flip actually uses (19–27 rad/s at
    # g = 3) or the cap silently under-pays the maneuver: at 8 rad/s a 0.3 s
    # flight could only ever collect 38% of one turn's credit, which quietly
    # made the flip worth less than the run-up.
    cfg.rewards["sideflip_progress"] = RewardTermCfg(
        func=microduck_mdp.sideflip_progress,
        weight=8.0,
        params={"target_angle": 2 * math.pi, "max_paid_rate": 35.0},
    )

    # Run-up: bounded potential on forward ground displacement before takeoff.
    # One-shot, so running back and forth cannot re-earn it.
    cfg.rewards["sideflip_runup"] = RewardTermCfg(
        func=microduck_mdp.sideflip_runup,
        weight=RUNUP_WEIGHT,
        params={"target_distance": RUNUP_DISTANCE_TARGET},
    )

    # The bridge: one-shot bonus for taking off after a real run. See
    # PLANT_WEIGHT — this is what connects "chạy lấy đà" to "nhảy".
    cfg.rewards["sideflip_plant"] = RewardTermCfg(
        func=microduck_mdp.sideflip_plant,
        weight=PLANT_WEIGHT,
    )

    # Push-off: bounded one-shot potential on the grounded CoM rise. Teaches
    # "crouch then extend" without paying for repeated bobbing.
    cfg.rewards["sideflip_launch"] = RewardTermCfg(
        func=microduck_mdp.sideflip_launch,
        weight=2.0,
        params={"target_rise": LAUNCH_RISE_TARGET},
    )

    # Pivot wind-up: bounded one-shot credit for trunk roll built up on the
    # ground before take-off. Without it the cold start has no gradient at all
    # (translation + jump are paid, but the spin that makes the flip possible
    # is not). Set the weight to 0.0 to ablate it.
    cfg.rewards["sideflip_windup"] = RewardTermCfg(
        func=microduck_mdp.sideflip_windup,
        weight=WINDUP_CREDIT_WEIGHT,
        params={"cap": WINDUP_CAP_RAD},
    )

    # Post-flip balance. The landing terms pay AT the touchdown instant; this
    # pays for the half-second AFTER it, which is what makes "flip once, then
    # stand still" the argmax instead of "hop again" (the 2.0 run ground out
    # 5–6 flips in a row because a re-hop was free).
    cfg.rewards["sideflip_settle"] = RewardTermCfg(
        func=microduck_mdp.sideflip_settle,
        weight=SETTLE_WEIGHT,
        params={"target_time": SETTLE_TIME_S},
    )
    # A second takeoff after the flip has landed: one penalty event per jump.
    # Positive quantity → NEGATIVE weight.
    cfg.rewards["sideflip_rejump"] = RewardTermCfg(
        func=microduck_mdp.sideflip_rejump_penalty,
        weight=REJUMP_WEIGHT,
    )
    # Residual roll after touchdown ("đáp đất vẫn còn đà"). Positive quantity →
    # NEGATIVE weight.
    cfg.rewards["sideflip_landing_spin"] = RewardTermCfg(
        func=microduck_mdp.sideflip_landing_spin,
        weight=LANDING_SPIN_WEIGHT,
    )
    # Grounded head posture (neck/head pitch vs HOME). Positive quantity →
    # NEGATIVE weight. Applies to the run and to standing, never to the flight.
    cfg.rewards["sideflip_head_posture"] = RewardTermCfg(
        func=microduck_mdp.sideflip_head_posture,
        weight=HEAD_POSTURE_WEIGHT,
        params={"joint_indices": microduck_mdp._SIDEFLIP_HEAD_JOINTS},
    )
    # Grounded trunk posture: shortfall below STAND_Z, normalised. Positive
    # quantity → NEGATIVE weight. This is what makes the squat actively bad, so
    # the run has to be tall (the viewer's "chạy ngồi" complaint).
    cfg.rewards["sideflip_trunk_posture"] = RewardTermCfg(
        func=microduck_mdp.sideflip_trunk_posture,
        weight=TRUNK_POSTURE_WEIGHT,
        params={
            "target_height": STAND_Z,
            "max_shortfall": POSTURE_SHORTFALL_MAX,
        },
    )
    # Head yaw/roll vs HOME, in EVERY phase. Measured 2.43 rad on model_5750 —
    # the head was turned backwards (the viewer's "đầu quay về sau"), which both
    # staggers the run and moves the CoM off the roll axis.
    cfg.rewards["sideflip_head_heading"] = RewardTermCfg(
        func=microduck_mdp.sideflip_head_heading,
        weight=HEAD_HEADING_WEIGHT,
        params={"joint_indices": microduck_mdp._SIDEFLIP_HEAD_YAW_JOINTS},
    )
    # Grounded trunk yaw+pitch rate². The run has to arrive at the plant pointing
    # straight, or the barrel roll goes diagonal (measured |yaw rate| 2.07 rad/s
    # while running, 0/16 run-up flips landed).
    cfg.rewards["sideflip_run_straightness"] = RewardTermCfg(
        func=microduck_mdp.sideflip_run_straightness,
        weight=RUN_STRAIGHT_WEIGHT,
    )

    # Landing annuities — all gated on run-up latch + full flip + touchdown.
    # Broad layers first (standup lesson: partial landing must score visibly),
    # then the sharp layer that finishes the last mile.
    cfg.rewards["sideflip_landing_composite"] = RewardTermCfg(
        func=microduck_mdp.sideflip_landing_composite,
        weight=4.0,
        params={
            "target_height":    STAND_Z,
            "height_std":       0.04,
            "upright_std":      0.40,
            "pose_std":         0.40,
            "joint_indices":    _LEG_JOINTS,
            "gate_lo":          LANDING_GATE_LO,
            "gate_hi":          LANDING_GATE_HI,
            "target_overrides": None,
        },
    )
    cfg.rewards["sideflip_upright_after_flip"] = RewardTermCfg(
        func=microduck_mdp.sideflip_upright_after_flip,
        weight=1.5,
        params={"gate_lo": LANDING_GATE_LO, "gate_hi": LANDING_GATE_HI},
    )
    cfg.rewards["sideflip_height_after_flip"] = RewardTermCfg(
        func=microduck_mdp.sideflip_height_after_flip,
        weight=1.0,
        params={
            "target_height": STAND_Z,
            "std":           0.04,
            "gate_lo":       LANDING_GATE_LO,
            "gate_hi":       LANDING_GATE_HI,
        },
    )
    cfg.rewards["sideflip_landing_sharp"] = RewardTermCfg(
        func=microduck_mdp.sideflip_landing_sharp,
        weight=2.0,
        params={
            "target_height": STAND_Z,
            "height_std":    0.015,
            "upright_std":   0.3,
            "gate_lo":       LANDING_GATE_LO,
            "gate_hi":       LANDING_GATE_HI,
        },
    )

    # Completion-gated height L1: makes crumple-camping net-negative after
    # the landing. SELF-NEGATING (returns −shortfall) → POSITIVE weight.
    cfg.rewards["sideflip_stand_tax"] = RewardTermCfg(
        func=microduck_mdp.sideflip_stand_tax,
        weight=5.0,
        params={
            "target_height": STAND_Z,
            "gate_lo":       LANDING_GATE_LO,
            "gate_hi":       LANDING_GATE_HI,
        },
    )

    # Flip-shape taxes (all positive quantities → negative weights).
    # Overspeed: one turn needs ω ≈ π·g/vz ≈ 19–27 rad/s over the launch
    # spawn's vz range at g = 3.0; 38 rad/s is ~1.4× that, so only a deliberate
    # whip trips it (taxing the required rate would punish every good flip).
    cfg.rewards["sideflip_overspeed"] = RewardTermCfg(
        func=microduck_mdp.sideflip_overspeed_penalty,
        weight=-0.05,
        params={"omega_max": 38.0},
    )
    # Over-rotation: ONE flip. SELF-NEGATING (returns −extra-turns) → POSITIVE
    # weight. This is what makes a second turn net-negative: the first turn
    # pays 8 × (that turn), an extra turn costs 5 × (that turn).
    cfg.rewards["sideflip_overrotation"] = RewardTermCfg(
        func=microduck_mdp.sideflip_overrotation_penalty,
        weight=5.0,
        params={"slack": math.radians(30.0)},
    )
    # Pure barrel roll: no yaw/pitch rotation once airborne.
    cfg.rewards["sideflip_axis"] = RewardTermCfg(
        func=microduck_mdp.sideflip_axis_penalty,
        weight=-0.1,
    )
    # Forward axis horizontal: dense gradient away from a somersault.
    cfg.rewards["sideflip_forward_axis"] = RewardTermCfg(
        func=microduck_mdp.sideflip_forward_axis_penalty,
        weight=-0.1,
    )
    # Stay in the sagittal lane through the run-up + flight.
    cfg.rewards["sideflip_lateral_vel"] = RewardTermCfg(
        func=microduck_mdp.sideflip_lateral_velocity_penalty,
        weight=-0.1,
    )

    # ── Sim2real regularisers ─────────────────────────────────────────────────
    # Motion-blockers stay near zero during discovery (the flip IS a large
    # angular-velocity + impact event); the polish pressure is introduced late
    # by curriculum (standup timing lesson).
    cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1)
    cfg.rewards["joint_torque_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torque_rate_l2, weight=0.0
    )

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.002   # must stay ≈0: the flip is ω
    cfg.rewards["angular_momentum"].weight = -0.001
    cfg.rewards.pop("soft_landing", None)

    # Arrival damper — trunk ω_xy² gated on standing height AND low tilt, so
    # neither the flight nor the landing impact is taxed. Curriculum-ramped.
    cfg.rewards["arrival_damping"] = RewardTermCfg(
        func=microduck_mdp.body_ang_vel_at_height,
        weight=0.0,
        params={
            "height_low":    0.09,
            "height_high":   0.11,
            "tilt_full_deg": 20.0,
            "tilt_zero_deg": 45.0,
            "asset_cfg":     SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    # |a_z| impact shaping — active from step 0 (a violent flip discovered
    # under zero impact cost locks in; the roulade run-2 lesson).
    # NOTE: trunk_vertical_accel_penalty is SELF-NEGATING (returns -|a_z|) →
    # POSITIVE weight.
    cfg.rewards["gentle_landing"] = RewardTermCfg(
        func=microduck_mdp.trunk_vertical_accel_penalty,
        weight=0.002,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )

    # Self-collision — LIGHT: a tucked flip needs body-on-body contact
    # (knees against trunk); a strong penalty would fight the tuck.
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-0.1,
        params={"sensor_name": self_collision_cfg.name},
    )

    # Always-on upright would oppose the flip; landing uprightness is handled
    # by the completion-gated terms above.
    if "upright" in cfg.rewards:
        del cfg.rewards["upright"]

    # ── Observations (identical layout to walking / standup policies) ─────────
    del cfg.observations["actor"].terms["base_lin_vel"]

    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )
    del cfg.observations["critic"].terms["foot_height"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    gravity_term_name = "projected_gravity"
    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64
    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 1
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64

    cfg.observations["actor"].terms["base_ang_vel"].noise    = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise       = Unoise(n_min=-0.001, n_max=0.001)
    cfg.observations["actor"].terms["joint_vel"].noise       = Unoise(n_min=-0.25, n_max=0.25)

    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        g = cfg.observations["actor"].terms[gravity_term_name]
        g.func = microduck_mdp.projected_gravity_imu_misaligned
        g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # Command obs slots: zero padding for BOTH head (4) and body (6) — the
    # flip is triggered by the policy switch, so the runtime sends zeros, but
    # the 61D layout parity with velocity/standup is kept unchanged.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6},
        )

    # ── Command: tiny noise around zero (kept for obs-shape parity) ──────────
    command = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs  = 0.0
    command.heading_command   = False
    command.ranges.heading    = None
    command.resampling_time_range = (EPISODE_LENGTH_S, EPISODE_LENGTH_S * 2)
    command.debug_vis = False
    command.ranges.lin_vel_x = (-0.01, 0.01)
    command.ranges.lin_vel_y = (-0.01, 0.01)
    command.ranges.ang_vel_z = (-0.05, 0.05)
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))

    # ── Terminations ──────────────────────────────────────────────────────────
    # Falling over is the task; the only hard failures are numerical
    # instability and a non-foot crash landing.
    if "fell_over" in cfg.terminations:
        del cfg.terminations["fell_over"]
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": (feet_ground_cfg.name, robot_ground_cfg.name)},
    )
    cfg.terminations["sideflip_nonfoot_contact"] = TerminationTermCfg(
        func=microduck_mdp.sideflip_nonfoot_ground_contact,
        time_out=False,
        params={
            "robot_sensor_name": robot_ground_cfg.name,
            "feet_sensor_name": feet_ground_cfg.name,
        },
    )
    # Topple: grounded while tilted past 75°. The crash sensor above only fires
    # on NON-foot contact, so a robot that keels over slowly and comes to rest
    # propped on a foot + knee kept one foot on the floor and coasted to the
    # timeout. Airborne roll is unaffected (this requires ground contact).
    cfg.terminations["sideflip_fell_over"] = TerminationTermCfg(
        func=microduck_mdp.sideflip_fell_over,
        time_out=False,
        params={
            "tilt_max_deg": 75.0,
            "robot_sensor_name": robot_ground_cfg.name,
        },
    )

    # ── Events ────────────────────────────────────────────────────────────────
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)

    # Run-up / launch / air / land spawn mix; also resets the state machine
    # (must run after reset_robot_joints — dict insertion order — because the
    # airborne tuck lerps FROM the HOME pose it wrote).
    cfg.events["set_sideflip_state"] = EventTermCfg(
        func=microduck_mdp.reset_sideflip_state,
        mode="reset",
        params={
            "stand_prob":          SPAWN_STAND_PROB,
            "launch_prob":         SPAWN_LAUNCH_PROB,
            "air_prob":            SPAWN_AIR_PROB,
            "land_prob":           SPAWN_LAND_PROB,
            "stand_z_min":         STAND_Z_RANGE[0],
            "stand_z_max":         STAND_Z_RANGE[1],
            "stand_tilt_max":      math.radians(5.0),
            "forward_vel_range":   SIDEFLIP_FORWARD_VEL_RANGE,
            "launch_roll_min":     LAUNCH_ROLL_RANGE[0],
            "launch_roll_max":     LAUNCH_ROLL_RANGE[1],
            "launch_z_min":        LAUNCH_Z_RANGE[0],
            "launch_z_max":        LAUNCH_Z_RANGE[1],
            "launch_vz_range":     LAUNCH_VZ_RANGE,
            "launch_omega_range":  LAUNCH_OMEGA_RANGE,
            "air_roll_min":        AIR_ROLL_RANGE[0],
            "air_roll_max":        AIR_ROLL_RANGE[1],
            "air_z_min":           AIR_Z_RANGE[0],
            "air_z_max":           AIR_Z_RANGE[1],
            "air_vz_range":        AIR_VZ_RANGE,
            "air_omega_range":     AIR_OMEGA_RANGE,
            "land_roll_min":       LAND_ROLL_RANGE[0],
            "land_roll_max":       LAND_ROLL_RANGE[1],
            "land_z_min":          LAND_Z_RANGE[0],
            "land_z_max":          LAND_Z_RANGE[1],
            "land_vz_range":       LAND_VZ_RANGE,
            "land_omega_range":    LAND_OMEGA_RANGE,
            "tuck_overrides":      TUCK_OVERRIDES,
            "tuck_factor_range":   (0.5, 1.0),
            "joint_noise_std":     0.05,
        },
    )

    if "push_robot" in cfg.events:
        del cfg.events["push_robot"]

    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_ARMATURE_RANDOMIZATION:
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": kp_range,
                "kd_range": kd_range,
            },
        )

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )

    # ── Terrain ───────────────────────────────────────────────────────────────
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # ── Curriculum ────────────────────────────────────────────────────────────
    if "terrain_levels" in cfg.curriculum:
        del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # Reverse-curriculum mix: the stand bucket dominates from step 0 (run →
    # plant → jump is the task), and its share RAMPS UP as the chain
    # consolidates. Airborne spawns never go to zero — they keep the frontier
    # and the last mile supplied with on-policy data — but they stay a small
    # minority so a flip is never something the episode *gives* the policy.
    cfg.curriculum["sideflip_spawn_mix"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={
            "event_name": "set_sideflip_state",
            "param_stages": [
                {
                    "step": 0,
                    "params": {
                        "stand_prob": SPAWN_STAND_PROB,
                        "launch_prob": SPAWN_LAUNCH_PROB,
                        "air_prob": SPAWN_AIR_PROB,
                        "land_prob": SPAWN_LAND_PROB,
                    },
                },
                {
                    "step": 3000 * 24,
                    "params": {
                        "stand_prob": 0.75,
                        "launch_prob": 0.09,
                        "air_prob": 0.11,
                        "land_prob": 0.05,
                    },
                },
                {
                    "step": 6000 * 24,
                    "params": {
                        "stand_prob": 0.82,
                        "launch_prob": 0.07,
                        "air_prob": 0.08,
                        "land_prob": 0.03,
                    },
                },
            ],
        },
    )

    # Upright-run window: the trunk height at which the run-up potential pays
    # full credit, and the takeoff height gate. Ramps in four stages because
    # going from the measured 0.066 m squat to 0.112 m is a different gait, not
    # a nudge (2500 iterations at the final window moved it 0.000 m). Each stage
    # asks for ~1.4 cm more than the last and pays full credit at its own height.
    cfg.curriculum["sideflip_posture_window"] = CurriculumTermCfg(
        func=microduck_mdp.sideflip_posture_curriculum,
        params={"z_stages": POSTURE_Z_STAGES},
    )

    # The posture TAXES ramp from ~0: an attempt-tax active while a hard skill
    # is being explored makes "do nothing" win, and that is exactly what the
    # first resumed run did (run_time -60% in 400 iterations, run_height flat).
    # Discovery first (the positive run-up gate is at full strength from step 0),
    # posture refinement second.
    cfg.curriculum["trunk_posture_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "sideflip_trunk_posture",
            "weight_stages": [
                {"step": 0,          "weight": -0.2},
                {"step": 1500 * 24,  "weight": -0.6},
                {"step": 3000 * 24,  "weight": TRUNK_POSTURE_WEIGHT},
            ],
        },
    )
    cfg.curriculum["head_posture_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "sideflip_head_posture",
            "weight_stages": [
                {"step": 0,          "weight": -0.15},
                {"step": 1500 * 24,  "weight": -0.6},
                {"step": 3000 * 24,  "weight": HEAD_POSTURE_WEIGHT},
            ],
        },
    )
    # Head yaw/roll and run straightness: these are the two measured causes of
    # "chạy loạng choạng, đầu quay về sau" (2.43 rad of head yaw, 2.07 rad/s of
    # trunk yaw rate while running). Ramped in over 1500 iterations for the same
    # reason as the posture taxes: a hard shock on a learned gait makes "stand
    # still" the cheapest option.
    cfg.curriculum["head_heading_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "sideflip_head_heading",
            "weight_stages": [
                {"step": 0,          "weight": -0.5},
                {"step": 600 * 24,   "weight": -1.0},
                {"step": 1500 * 24,  "weight": HEAD_HEADING_WEIGHT},
            ],
        },
    )
    cfg.curriculum["run_straightness_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "sideflip_run_straightness",
            "weight_stages": [
                {"step": 0,          "weight": -0.15},
                {"step": 600 * 24,   "weight": -0.35},
                {"step": 1500 * 24,  "weight": RUN_STRAIGHT_WEIGHT},
            ],
        },
    )

    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    {"step": 0,         "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                    {"step": 1500 * 24, "range": 0.015},
                ],
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    {"step": 0,         "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                ],
            },
        )

    # Smoothness ramps — introduced only after the flip exists (any
    # attempt-tax active during discovery prevents the maneuver from being
    # found at all: the standup timing lesson).
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "action_rate_l2",
            "weight_stages": [
                {"step": 0,          "weight": -0.1},
                {"step": 2000 * 24,  "weight": -0.2},
                {"step": 4000 * 24,  "weight": -0.4},
            ],
        },
    )

    cfg.curriculum["arrival_damping_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "arrival_damping",
            "weight_stages": [
                {"step": 0,          "weight": 0.0},
                {"step": 3000 * 24,  "weight": -0.025},
                {"step": 5000 * 24,  "weight": -0.05},
            ],
        },
    )
    cfg.curriculum["torque_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "joint_torque_rate_l2",
            "weight_stages": [
                {"step": 0,          "weight": 0.0},
                {"step": 3000 * 24,  "weight": -5e-4},
                {"step": 5000 * 24,  "weight": -1e-3},
            ],
        },
    )
    cfg.curriculum["gentle_landing_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            # POSITIVE weights: the func is self-negating (returns -|a_z|).
            "reward_name":   "gentle_landing",
            "weight_stages": [
                {"step": 0,          "weight": 0.002},
                {"step": 3000 * 24,  "weight": 0.005},
            ],
        },
    )

    # ── Diagnostics ──────────────────────────────────────────────────────────
    # Observation only: no reward reads these. sideflip_ground_spin is a per-step
    # mean (visible from iteration 0); the plant_* pair is latched at the last
    # real takeoff and read at episode end (reduce="last"), so it says how much
    # trunk spin the run-up + plant actually produced — the quantity that decides
    # whether one turn is reachable (11–18 rad/s at g = 2).
    cfg.metrics["sideflip_ground_spin"] = MetricsTermCfg(
        func=microduck_mdp.sideflip_ground_spin,
    )
    cfg.metrics["sideflip_plant_spin"] = MetricsTermCfg(
        func=microduck_mdp.sideflip_plant_spin,
        reduce="last",
    )
    cfg.metrics["sideflip_plant_runup"] = MetricsTermCfg(
        func=microduck_mdp.sideflip_plant_runup,
        reduce="last",
    )
    # Takeoff trunk height and the running trunk height: together with STAND_Z
    # these say whether the duck runs upright or in a squat, and whether the
    # height gate is actually reachable (see the cfg's UPRIGHT RUN section).
    cfg.metrics["sideflip_plant_height"] = MetricsTermCfg(
        func=microduck_mdp.sideflip_plant_height,
        reduce="last",
    )
    cfg.metrics["sideflip_run_height"] = MetricsTermCfg(
        func=microduck_mdp.sideflip_run_height,
    )
    cfg.metrics["sideflip_run_time"] = MetricsTermCfg(
        func=microduck_mdp.sideflip_run_frac,
    )
    # Head yaw/roll deviation and trunk yaw rate while running: the two numbers
    # behind "chạy loạng choạng, đầu quay về sau". Both must fall toward 0.
    cfg.metrics["sideflip_head_yaw"] = MetricsTermCfg(
        func=microduck_mdp.sideflip_head_yaw,
        params={"joint_indices": microduck_mdp._SIDEFLIP_HEAD_YAW_JOINTS},
    )
    cfg.metrics["sideflip_run_yaw"] = MetricsTermCfg(
        func=microduck_mdp.sideflip_run_yaw_rate,
    )

    return cfg


# ── RL runner config ──────────────────────────────────────────────────────────

MicroduckSideflipRlCfg = RslRlOnPolicyRunnerCfg(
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
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="microduck_sideflip",
    run_name="microduck_sideflip",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=12_000,
)
