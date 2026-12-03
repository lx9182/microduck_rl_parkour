"""Watch a trained Webster policy in the native MuJoCo viewer.

Each episode is the full trick: stand, crouch, ~375 deg somersault, land on both
feet, hold the stand. Episodes reset when they end, so the trick loops.

    .venv\\Scripts\\python.exe scripts\\watch_webster.py ^
        --checkpoint logs\\rsl_rl\\microduck_webster\\<run>\\model_2000.pt --num-envs 4

Keys: Space run/pause - Enter reset - , / . change focused env - R debug visuals
- P plots - IJKL/UO pan the view centre - mouse rotates and zooms.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.viewer_config import ViewerConfig

import mjlab_microduck.tasks  # noqa: F401  (populates the task registry)

TASK = "Mjlab-Webster-Flat-MicroDuck"

# Layout for several envs on one screen. Physics is per-env, so the robots can be
# moved together without being able to collide. The grid sits away from the world
# origin because the viewer draws an axis triad there and it cannot be disabled.
GRID_SPACING = 0.55
GRID_OFFSET = 4.0


def build_env(args) -> ManagerBasedRlEnv:
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = args.num_envs

    # One clean standing start per episode: no reverse-curriculum spawn.
    if "track_reverse_spawn" in cfg.events:
        cfg.events["track_reverse_spawn"].params["prob"] = 0.0
    cfg.curriculum = {}

    cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_BODY
    cfg.viewer.body_name = "trunk_base"
    cfg.viewer.distance = args.distance
    cfg.viewer.elevation = args.elevation
    cfg.viewer.width = args.width
    cfg.viewer.height = args.height
    cfg.viewer.max_extra_envs = max(0, args.num_envs - 1)

    layout = None
    if args.num_envs > 1:
        cols = int(math.ceil(math.sqrt(args.num_envs)))
        rows = int(math.ceil(args.num_envs / cols))
        layout = (cols, rows)
        # Free camera aimed at the middle of the group, not at env 0.
        cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
        cfg.viewer.lookat = (
            GRID_OFFSET,
            GRID_OFFSET + (rows - 1) * GRID_SPACING / 2.0,
            0.09,
        )

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)

    if layout is not None:
        cols, rows = layout
        origins = env.scene.terrain.env_origins
        new = origins.clone()
        for i in range(args.num_envs):
            row, col = divmod(i, cols)
            new[i, 0] = GRID_OFFSET + (col - (cols - 1) / 2.0) * GRID_SPACING
            new[i, 1] = GRID_OFFSET + (row - (rows - 1) / 2.0) * GRID_SPACING
        origins.copy_(new)
        env.reset()
    return env


def make_pan_callback(holder: dict):
    """Pan the view centre with IJKL/UO.

    mjlab applies cfg.lookat once at startup and never again, so writing
    cam.lookat from a key callback sticks. mjlab's own bindings already use
    Space / Enter / R / A / P / , . / arrows, so this uses the keys it leaves.
    """
    step = 0.05
    delta_by_key = {
        ord("J"): (0.0, -step, 0.0),
        ord("L"): (0.0, step, 0.0),
        ord("I"): (step, 0.0, 0.0),
        ord("K"): (-step, 0.0, 0.0),
        ord("U"): (0.0, 0.0, step),
        ord("O"): (0.0, 0.0, -step),
    }

    def _callback(key: int) -> None:
        outer = holder.get("viewer")
        if outer is None or getattr(outer, "viewer", None) is None:
            return
        delta = delta_by_key.get(key)
        if delta is None:
            return
        cam = outer.viewer.cam
        cam.lookat = tuple(float(c) + d for c, d in zip(cam.lookat, delta))
        outer.log(f"[INFO] lookat {tuple(round(c, 3) for c in cam.lookat)}")

    return _callback


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--distance", type=float, default=1.6)
    p.add_argument("--elevation", type=float, default=-12.0)
    p.add_argument("--width", type=int, default=1000)
    p.add_argument("--height", type=int, default=700)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    configure_torch_backends()
    env = build_env(args)

    agent_cfg = load_rl_cfg(TASK)
    vec = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(
        vec, asdict(agent_cfg), device=env.device
    )
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True,
                map_location=env.device)
    policy = runner.get_inference_policy(device=env.device)

    holder: dict = {}
    viewer = NativeMujocoViewer(vec, policy, key_callback=make_pan_callback(holder))
    holder["viewer"] = viewer
    # The env's debug visualisation (an axis triad per env) is off by default;
    # the viewer's R key turns it back on.
    viewer._show_debug_vis = False

    env.reset(seed=args.seed)
    print("pan: J/L = y, I/K = x, U/O = height   (Enter resets, Space pauses)")
    viewer.run()
    env.close()


if __name__ == "__main__":
    main()
