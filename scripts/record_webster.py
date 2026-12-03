"""Render a trained Webster policy to video - the same rollout that gets scored.

One env, standing spawn, the policy's own actions, one frame per control step.
Terminations are disabled so the clip is not cut at the first topple: what you
see is what the policy does.

Usage:
    .venv\\Scripts\\python.exe scripts\\record_webster.py ^
        --checkpoint logs\\rsl_rl\\microduck_webster\\<run>\\model_2000.pt ^
        --out logs\\webster_clip --speed 1.0 --speed 0.5
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.viewer_config import ViewerConfig

import mjlab_microduck.tasks  # noqa: F401  (populates the task registry)

TASK = "Mjlab-Webster-Flat-MicroDuck"

# Viewer layout for several envs: physics is per-env, so the robots can share the
# screen without being able to collide. The grid is offset from the world origin
# because the native viewer draws an axis triad there and it cannot be disabled.
GRID_SPACING = 0.55
GRID_OFFSET = 4.0


def build_env(args, render_mode: str | None = "rgb_array", for_viewer: bool = False):
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = args.num_envs
    if not for_viewer:
        # Recording: one uninterrupted rollout, no auto-resets mid-clip.
        cfg.episode_length_s = 1.0e6
        cfg.terminations = {k: v for k, v in cfg.terminations.items() if v.time_out}

    # One clean standing start: no reverse-curriculum spawn.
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
    if for_viewer and args.num_envs > 1:
        n = args.num_envs
        cols = int(math.ceil(math.sqrt(n)))
        rows = int(math.ceil(n / cols))
        layout = (n, cols, rows)
        # Free camera aimed at the middle of the group, not at env 0.
        cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
        cfg.viewer.lookat = (
            GRID_OFFSET,
            GRID_OFFSET + (rows - 1) * GRID_SPACING / 2.0,
            0.09,
        )

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)

    if layout is not None:
        n, cols, rows = layout
        origins = env.scene.terrain.env_origins
        new = origins.clone()
        for i in range(n):
            row, col = divmod(i, cols)
            new[i, 0] = GRID_OFFSET + (col - (cols - 1) / 2.0) * GRID_SPACING
            new[i, 1] = GRID_OFFSET + (row - (rows - 1) / 2.0) * GRID_SPACING
        origins.copy_(new)
        env.reset()
    return env


def load_policy(env, checkpoint: str):
    agent_cfg = load_rl_cfg(TASK)
    vec = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(
        vec, asdict(agent_cfg), device=env.device
    )
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True,
                map_location=env.device)
    return vec, runner.get_inference_policy(device=env.device)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="logs/webster_clip")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=float, action="append", default=None,
                   help="playback speed multiplier (repeatable)")
    p.add_argument("--distance", type=float, default=1.0)
    p.add_argument("--elevation", type=float, default=-10.0)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--device", default=None)
    p.add_argument("--png-every", type=int, default=0,
                   help="also write every Nth frame as PNG (for contact sheets)")
    args = p.parse_args()

    configure_torch_backends()
    env = build_env(args)
    vec, policy = load_policy(env, args.checkpoint)

    env.reset(seed=args.seed)
    obs = vec.get_observations()

    frames = []
    png_dir = Path(args.out) / "frames"
    for i in range(args.steps):
        with torch.no_grad():
            act = policy(obs)
        obs = vec.step(act)[0]
        frame = env.render()
        if frame is None:
            continue
        frames.append(frame)
        if args.png_every > 0 and i % args.png_every == 0:
            from PIL import Image

            png_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame).save(png_dir / f"f{i:03d}.png")
    print(f"rendered {len(frames)} frames")

    import mediapy as media

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / 50.0
    for speed in args.speed or [1.0]:
        path = out / f"policy_{speed:g}x.mp4"
        media.write_video(str(path), frames, fps=int(round((1.0 / dt) * speed)))
        print(f"video -> {path.resolve()}  ({speed:g}x)")


if __name__ == "__main__":
    main()
