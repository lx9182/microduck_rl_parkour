# learning to webster 🦆🤸

![one-step webster: crouch, ~375° somersault, land on both feet, hold the stand](webster.gif)

*the trained policy, rendered from the checkpoint*

![the same policy in the native viewer, four environments at once](webster2.gif)

*same policy in the native viewer, four environments at once*

a microduck policy that does a one-step webster (front somersault from standing):
crouch, jump, ~375° of rotation, land on both feet, stay standing. trained with
ppo in this repo's simulator.

this repo is a fork of [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl#readme) —
go read that one for everything else (robot, bam actuators, walking policies,
export/publish pipeline, all the other tasks). this readme only covers the
webster bit.

## quick start

```bash
# install (needs uv; on windows use the .venv that uv creates)
uv sync

# is the task there? look for Mjlab-Webster-Flat-MicroDuck
uv run list-envs

# smoke test first, always. 64 envs, 5 iterations, ~2 min
uv run train Mjlab-Webster-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5

# the real thing: ~2000 iterations at 1024 envs (1.5-2 h on a 6 GB gpu).
# the flip shows up around iteration 1000, the clean landing around 1500-2000.
uv run train Mjlab-Webster-Flat-MicroDuck --env.scene.num-envs 1024 --agent.max_iterations 2000

# watch it. checkpoints land in logs/rsl_rl/microduck_webster/<timestamp>/
uv run python scripts/watch_webster.py --checkpoint logs/rsl_rl/microduck_webster/<run>/model_XXXX.pt --num-envs 4
```

`watch_webster.py` keys: space pause, enter reset, `,` / `.` switch env, `r` debug
visuals, `p` plots, `ijkl` + `u` / `o` move the view centre, mouse rotates and zooms.

or use the stock viewer: `uv run play Mjlab-Webster-Flat-MicroDuck --checkpoint-file <same path>`.

note: this task was developed when the repo still used all-plastic servos. if you
want the exact dynamics of the reference run, prefix commands with
`MICRODUCK_PLASTIC_GEARS=1`. metal gears (the current default) train fine too.

## what the duck actually does

- gravity is **2.0 m/s²** (0.2 g), flat ground, no ledge, no run-up. at 9.81 the
  standing jump buys ~0.26 s of air and the duck can only get ~6.4 rad/s of spin
  out of a plant — that's 254°, measured, not enough for a full turn. lowering
  gravity was the only lever left, because it stretches the flight by the same
  factor it slows the rotation. this is a demo, not something you can run on the
  real robot.
- the "step" is a staggered stance (one foot forward), not a walking approach: a
  10-keyframe spline can't represent a ~5 Hz gait, it just aliases into standing.
- it's a single policy, 61d obs (the contract every microduck policy shares), 14
  servo outputs. no phase clock, no policy switching.

## the idea: throw away the reward stack, track a reference

hand-tuning 28 reward terms against one gravity and one flight budget meant every
constant went stale the moment either changed. instead we recorded a good
trajectory once (a cem search over 10 x 14 servo keyframes, at 2.0 m/s²), shipped
it in `src/mjlab_microduck/assets/webster/`, and the reward just says "be this".

```python
# per step: gaussian on how far each joint is from the reference at this phase
err2 = (q - q_ref[phase]).pow(2).mean(dim=-1)
return torch.exp(-err2 / std**2)      # same for root pos / orientation / velocities
```

it works, but it has a nasty property: an exponential is **zero and flat** when
the error is large. measured, a policy standing upright while the reference is
inverted scored `exp(-(1.5/0.3)²) ≈ 1e-11`, with a gradient ~10^8 times smaller
than an action-space objective. 2000 iterations of ppo never even attempted the
flip. so three extra terms exist, and they are the reason this trains at all:

**1. imitate the actions, not just the pose.** the same 140 numbers that produced
the flip are a servo-offset target per phase. actions are bounded (±1.5 rad), so
the error is bounded and the gradient is never exactly zero — the policy is told
*what to do* at every phase instead of only where it should end up.

```python
a_ref = spline(params, phase)                    # 10 keyframes, catmull-rom
return torch.exp(-(a - a_ref).pow(2).mean() / 0.5**2)
```

**2. pay for rotation progress, not for arriving.** accumulating airborne pitch
gives a positive gradient from 0°, which no gaussian gives. it's potential-based
(pay the delta, cap at one turn) so holding a pose can't farm it, it's gated on
being airborne so spinning on the floor can't either, and purity is checked on
the body's lateral axis so only a real somersault counts, not a yaw spin.

```python
inc = |omega_pitch| * dt * purity * airborne
accum += inc
reward = (min(accum, 2*pi) - paid) / (2*pi)      # paid = last capped value
```

**3. make the jump mandatory.** this is the one that fixed it. with only soft
rewards the policy found a static optimum and sat in it: measured, it parked at
50.3° of tilt (4.7° under the `fell_over` guard) and collected the standing-still
share of every term for 3 s. no reward weight wins against that, so it is a
constraint now — an episode that starts before the reference's takeoff has to be
airborne by the reference's apex, or it ends.

```python
never_lifted = z_robot < z_ref[phase] - 0.06     # 6 cm of rise required
return (spawned_before_takeoff) & (phase >= apex) & never_lifted
```

two more things keep it honest: episodes sometimes start part-way through the
maneuver (reverse curriculum, 50%, walked backwards over training) so the last
mile gets on-policy data, and the topple guard (grounded and tilted past 55°)
stops the "lie just under the threshold" trick.

the reference's post-landing tail also had to be repaired: holding its final servo
command doesn't settle, it rocks with a ~0.6 s period (6° -> 39° -> 6°). the
shipped reference blends into the neutral stand instead. that's the difference
between a policy that lands and one that lands, stands for 2.4 s and looks fine
doing it.

## files changed vs upstream

| file | what it is |
|---|---|
| `src/mjlab_microduck/tasks/microduck_webster_env_cfg.py` | the task: rewards, terminations, reverse curriculum, episode length |
| `src/mjlab_microduck/tasks/microduck_webster_base_env_cfg.py` | shared base: robot, domain randomisation, 48d obs + noise, sensors |
| `src/mjlab_microduck/tasks/mdp.py` | added the tracking rewards, the progress term, the takeoff gate, the topple guard |
| `src/mjlab_microduck/assets/webster/` | the 130-frame reference (2.6 s at 50 Hz) and its 10x14 servo keyframes |
| `src/mjlab_microduck/tasks/__init__.py` | registers `Mjlab-Webster-Flat-MicroDuck` |
| `scripts/watch_webster.py` | native viewer, multi-env grid, view-centre pan keys |
| `tests/test_webster_cfg.py` | 14 cpu-only invariants (gate semantics, episode length, reference shape, reward signs) |

run the tests with `uv run --with pytest pytest tests/test_webster_cfg.py`.

## what it doesn't do

- it does not work at real gravity, and it isn't meant to.
- no run-up. the approach is one staggered stance, because the reference spline
  can't hold a real gait. adding 2-3 steps before the flip needs a different
  reference (or a walking policy plus a handoff, which is a different project).
- "stand still before the flip" isn't in here either: we tried, twice. the stand
  pose isn't a static equilibrium at 0.2 g, so waiting is itself a skill, and an
  unpaid pause loses to a cheap wobble. it lives in the git history, not in code.
