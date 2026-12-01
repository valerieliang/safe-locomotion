"""Close-up stills of a trained policy walking on flat ground, stairs and a ramp (for slides).

One robot per terrain type (env 0 flat, env 1 stairs, env 2 ramp, pinned to --row), all walking forward at a constant
command with the trained policy. At each of --capture_steps the camera is placed beside each robot (offset given in the
robot's heading frame) and a PNG is saved, so you can pick the best moment. The terrain's white marble is replaced by a
plain coloured surface so steps and slopes are visible through shading.

Usage (repo root, Isaac Lab venv active):
    python scripts/robot_screenshot.py --headless --enable_cameras
    python scripts/robot_screenshot.py --headless --enable_cameras --row 7 --color 0.35 0.55 0.75 --capture_steps 80 140
Output: results/figures/robot_<type>_row<r>_step<k>.png
"""

import argparse
import math

from isaaclab.app import AppLauncher

DEFAULT_CKPT = "logs/rsl_rl/safeloco_g1_b0_v1/2026-11-09_20-12-13_b0v1_seed0/model_14999.pt"
TYPES = ("flat", "stairs", "ramp")

parser = argparse.ArgumentParser(description="Screenshots of a trained robot on flat / stairs / ramp.")
parser.add_argument("--task", default="SafeLoco-G1-B0-v1")
parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
parser.add_argument("--row", type=int, default=6, help="Terrain row (difficulty 0-9) for stairs and ramp.")
parser.add_argument("--speed", type=float, default=0.5, help="Constant forward command (m/s).")
parser.add_argument("--capture_steps", type=int, nargs="+", default=[60, 110, 160, 210],
                    help="Policy steps (50 per second) at which to capture.")
parser.add_argument("--cam_offset", type=float, nargs=3, default=[2.3, -2.0, 0.9],
                    help="Camera position relative to the robot in its heading frame: forward, left, up (m).")
parser.add_argument("--color", type=float, nargs=3, default=[0.62, 0.50, 0.38], help="Terrain RGB in 0-1 (sandstone).")
parser.add_argument("--keep_marble", action="store_true", help="Keep the original white marble terrain material.")
parser.add_argument("--width", type=int, default=2560)
parser.add_argument("--height", type=int, default=1440)
parser.add_argument("--warmup", type=int, default=30, help="Render passes before each capture.")
parser.add_argument("--outdir", default="results/figures")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import os  # noqa: E402
from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from PIL import Image  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import safe_locomotion.tasks  # noqa: F401, E402
from safe_locomotion.parse_cfg import parse_env_cfg  # noqa: E402
from safe_locomotion.tasks.mdp.pinning import pin_terrain  # noqa: E402


def yaw_of(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=len(TYPES),
                        entry_point_key="play_pinned_env_cfg_entry_point")
    cfg.commands.base_velocity.ranges.lin_vel_x = (args.speed, args.speed)
    cfg.viewer.origin_type = "world"
    cfg.viewer.resolution = (args.width, args.height)
    if not args.keep_marble:
        cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(args.color), roughness=0.6)
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")

    genv = gym.make(args.task, cfg=cfg, render_mode="rgb_array")
    env = RslRlVecEnvWrapper(genv, clip_actions=agent_cfg.clip_actions)
    uenv = env.unwrapped
    for i, t in enumerate(TYPES):
        pin_terrain(uenv, t, args.row, env_ids=torch.tensor([i], device=uenv.device))
    env.reset()

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = obs

    robot = uenv.scene["robot"]
    sim = uenv.sim
    os.makedirs(args.outdir, exist_ok=True)
    for _ in range(100):  # render pipeline warm-up (first frames come back empty)
        sim.render()
    genv.render()

    captures = set(args.capture_steps)
    for step in range(1, max(captures) + 1):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
        if step not in captures:
            continue
        for i, t in enumerate(TYPES):
            pos = robot.data.root_pos_w[i].cpu().numpy()
            yaw = yaw_of(robot.data.root_quat_w[i].cpu())
            f, l, u = args.cam_offset
            c, s = math.cos(yaw), math.sin(yaw)
            eye = (pos[0] + c * f - s * l, pos[1] + s * f + c * l, pos[2] + u)
            target = (pos[0], pos[1], pos[2] - 0.15)
            sim.set_camera_view(eye=eye, target=target)
            for _ in range(args.warmup):
                sim.render()
            img = np.asarray(genv.render())
            if img.ndim != 3 or img.max() == 0:
                print(f"[WARN] {t} step {step}: empty frame", flush=True)
                continue
            name = f"robot_{t}_row{args.row}_step{step}.png" if t != "flat" else f"robot_flat_step{step}.png"
            Image.fromarray(img[..., :3].astype(np.uint8)).save(os.path.join(args.outdir, name))
            print(f"[saved] {name}  robot z={pos[2]:.2f}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
