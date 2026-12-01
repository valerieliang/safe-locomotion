"""Render still images of the training terrain (10 difficulty rows x 20 columns: flat / stairs / ramp) for slides.

Builds the training environment, does not step physics (robots stay in their standing reset pose), points the camera at
a few preset views and saves one PNG per view.

Usage (repo root, Isaac Lab venv active):
    python scripts/terrain_screenshot.py --headless --enable_cameras
    python scripts/terrain_screenshot.py --headless --enable_cameras --num_envs 50 --views oblique closeup
    python scripts/terrain_screenshot.py --headless --enable_cameras --hide_robots --width 3840 --height 2160
Output: results/figures/terrain_<view>.png

Layout (Isaac Lab terrain generator, centred on the origin): difficulty rows along +x (row 0 at x = -40 m, row 9 at
x = +40 m); columns along +y, columns 0-3 flat, 4-11 stairs, 12-19 ramp (proportions 0.2 / 0.4 / 0.4).
"""

import argparse

from isaaclab.app import AppLauncher

VIEWS = {
    # name: (eye, lookat) in metres, world frame
    "top": ((-1.0, 0.0, 175.0), (0.0, 0.0, 0.0)),  # straight down, columns left-right, row 0 at the bottom
    "oblique": ((-105.0, 0.0, 62.0), (8.0, 0.0, -6.0)),  # from the easy end, difficulty increases away from camera
    "corner": ((-80.0, -115.0, 72.0), (2.0, 4.0, -4.0)),  # three-quarter view of the whole grid
    "closeup": ((6.0, -2.0, 13.0), (30.0, 18.0, -1.0)),  # hardest rows where stairs (left) meet ramps (right)
}

parser = argparse.ArgumentParser(description="Render screenshots of the training terrain.")
parser.add_argument("--task", default="SafeLoco-G1-B0-v1")
parser.add_argument("--num_envs", type=int, default=1, help="Robots in the scene (they start on row 0).")
parser.add_argument("--hide_robots", action="store_true", help="Terrain only.")
parser.add_argument("--views", nargs="+", default=list(VIEWS), choices=list(VIEWS))
parser.add_argument("--width", type=int, default=2560)
parser.add_argument("--height", type=int, default=1440)
parser.add_argument("--warmup", type=int, default=40, help="Render passes per view before capturing (lets RTX settle).")
parser.add_argument("--outdir", default="results/figures")
parser.add_argument("--color", type=float, nargs=3, default=None,
                    help="Replace the white marble with a plain colour (RGB 0-1), e.g. 0.30 0.24 0.18.")
parser.add_argument("--contrast", type=float, default=1.0,
                    help="Post-process: stretch levels (1 %% clip) and multiply contrast by this factor; 1 = off.")
parser.add_argument("--suffix", default="", help="Appended to output file names, e.g. _dark.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from PIL import Image, ImageEnhance, ImageOps  # noqa: E402
from pxr import UsdGeom  # noqa: E402

import safe_locomotion.tasks  # noqa: F401, E402
from safe_locomotion.parse_cfg import parse_env_cfg  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.viewer.origin_type = "world"
    cfg.viewer.resolution = (args.width, args.height)
    cfg.viewer.eye, cfg.viewer.lookat = VIEWS[args.views[0]]
    cfg.commands.base_velocity.debug_vis = False  # no command arrows
    if args.color is not None:
        cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(args.color), roughness=0.7)
    env = gym.make(args.task, cfg=cfg, render_mode="rgb_array")
    env.reset()
    sim = env.unwrapped.sim

    if args.hide_robots:
        stage = omni.usd.get_context().get_stage()
        for prim in stage.Traverse():
            if prim.GetName() == "Robot":
                UsdGeom.Imageable(prim).MakeInvisible()

    os.makedirs(args.outdir, exist_ok=True)
    # the first frames after start-up come back empty while the render pipeline warms up
    for _ in range(4 * args.warmup):
        sim.render()
    env.render()
    for name in args.views:
        eye, lookat = VIEWS[name]
        sim.set_camera_view(eye=eye, target=lookat)
        for _ in range(args.warmup):
            sim.render()
        img = np.asarray(env.render())
        if img.ndim != 3 or img.max() == 0:
            print(f"[WARN] view {name}: empty frame (shape {img.shape}); try a larger --warmup", flush=True)
            continue
        path = os.path.join(args.outdir, f"terrain_{name}{args.suffix}.png")
        pil = Image.fromarray(img[..., :3].astype(np.uint8))
        if args.contrast != 1.0:
            pil = ImageEnhance.Contrast(ImageOps.autocontrast(pil, cutoff=1)).enhance(args.contrast)
        pil.save(path)
        print(f"[saved] {path}  ({img.shape[1]}x{img.shape[0]})", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
