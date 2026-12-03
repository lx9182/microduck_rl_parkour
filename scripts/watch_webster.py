"""Watch a trained Webster policy in the native MuJoCo viewer.

Every episode is the full trick: stand, crouch, 375 deg somersault, land on both
feet, hold the stand. Episodes reset when they end, so the trick loops.

Usage:
    .venv\\Scripts\\python.exe scripts\\watch_webster.py ^
        --checkpoint logs\\rsl_rl\\microduck_webster\\<run>\\model_2000.pt --num-envs 4

Keys: Space run/pause - Enter reset - , / . change focused env - R debug visuals
- P plots - IJKL/UO pan the view centre - mouse rotates and zooms.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from record_webster import build_env, load_policy  # noqa: E402

from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.viewer import NativeMujocoViewer  # noqa: E402

import mjlab_microduck.tasks  # noqa: F401,E402


def make_pan_callback(holder: dict):
    """Pan the view centre with IJKL/UO.

    mjlab applies ``cfg.lookat`` once at startup and never again, so writing
    ``cam.lookat`` from a key callback sticks. mjlab's own bindings already use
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
    env = build_env(args, render_mode=None, for_viewer=True)
    vec, policy = load_policy(env, args.checkpoint)

    holder: dict = {}
    viewer = NativeMujocoViewer(
        vec, policy, key_callback=make_pan_callback(holder)
    )
    holder["viewer"] = viewer
    # The env's debug visualisation (an axis triad per env) is off by default;
    # the viewer's R key turns it back on.
    viewer._show_debug_vis = False

    env.reset(seed=args.seed)
    print("pan: J/L = y, I/K = x, U/O = height")
    viewer.run()
    env.close()


if __name__ == "__main__":
    main()
