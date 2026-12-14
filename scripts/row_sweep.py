"""Quick capability check: sweep a checkpoint over terrain type x row.

For every (terrain type, row) pin N robots there (spread over the type's columns), command a constant forward
velocity, switch off pushes and the curriculum, run ONE 20 s episode per robot, and report per cell:
success rate (did not fall), mean distance walked from spawn, and the mean safety counters
(scripts use mdp.safety_counters: docs/reference/terrain_spec.md section 7 definitions).

This is NOT the official evaluation harness: friction/mass randomization from training startup events is still on,
the terrain is the training terrain (not the eval-seed terrain), and spawn pose follows the training reset event.

Usage (from the repo root):
    python scripts/row_sweep.py --task SafeLoco-G1-Baseline-v1 --headless --checkpoint logs/rsl_rl/safeloco_g1_baseline_v1/<run>/model_1000.pt
    python scripts/row_sweep.py ... --num_robots 50 --types stairs ramp --rows 0 3 6 9 --csv outputs/sweep.csv
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parent / "rsl_rl"))
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Sweep a checkpoint over terrain type x row.")
parser.add_argument("--task", type=str, default="SafeLoco-G1-Baseline-v1", help="Task name (needs a pinned play config).")
parser.add_argument("--num_robots", type=int, default=50, help="Robots per (type, row) cell.")
parser.add_argument("--forward_speed", type=float, default=0.5, help="Constant forward command (m/s).")
parser.add_argument("--types", nargs="+", default=["flat", "stairs", "ramp"], choices=["flat", "stairs", "ramp"])
parser.add_argument("--rows", type=int, nargs="+", default=None, help="Rows to sweep (default: all rows).")
parser.add_argument("--csv", type=str, default=None, help="CSV output path (default: outputs/row_sweep_<run>_<ckpt>.csv).")
parser.add_argument("--disable_fabric", action="store_true", default=False)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import csv
import math
import os

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import safe_locomotion.tasks  # noqa: F401
from safe_locomotion.parse_cfg import parse_env_cfg
from safe_locomotion.tasks.mdp.pinning import pin_terrain
from safe_locomotion.tasks.mdp.safety_counters import get_safety_counters

COLUMNS = [
    "terrain",
    "row",
    "param_lo",
    "param_hi",
    "n",
    "success_rate",
    "mean_distance_m",
    "mean_path_length_m",
    "mean_joint_pos_limit_steps",
    "mean_joint_vel_limit_steps",
    "mean_joint_limit_steps",
    "mean_contact_steps",
    "mean_episode_steps",
]


def row_param_range(env_cfg, terrain_type: str, row: int):
    """Nominal difficulty parameter range of a row: step height (m) for stairs, slope (deg) for ramps."""
    gen = env_cfg.scene.terrain.terrain_generator
    lo_d, hi_d = row / gen.num_rows, (row + 1) / gen.num_rows  # tiles add a uniform jitter within the row
    if terrain_type == "stairs":
        a, b = gen.sub_terrains["stairs_up"].step_height_range
        return a + lo_d * (b - a), a + hi_d * (b - a)
    if terrain_type == "ramp":
        a, b = gen.sub_terrains["ramp_up"].slope_range
        return tuple(math.degrees(math.atan(a + d * (b - a))) for d in (lo_d, hi_d))
    return float("nan"), float("nan")


@torch.inference_mode()
def run_cell(env, policy, terrain_type: str, row: int, num_robots: int) -> dict:
    """Pin all robots to (type, row), run one episode each, return per-robot first-episode records."""
    u = env.unwrapped
    counters = get_safety_counters(u)
    pin_terrain(u, terrain_type, row)
    obs, _ = env.reset()
    n = u.num_envs
    done_mask = torch.zeros(n, dtype=torch.bool, device=u.device)
    rec = {k: torch.zeros(n, device=u.device) for k in
           ("fell", "distance", "path_length", "joint_pos_limit_steps", "joint_vel_limit_steps", "joint_limit_steps",
            "contact_steps", "episode_steps")}
    for _ in range(u.max_episode_length + 2):
        obs, _, dones, _ = env.step(policy(obs))
        new = dones.bool() & ~done_mask  # first episode of these robots just ended; counters hold it in last_*
        if new.any():
            for k in rec:
                rec[k][new] = getattr(counters, f"last_{k}")[new].float()
            done_mask |= new
        if done_mask.all():
            break
    assert done_mask.all(), "some robots did not finish an episode"
    return rec


def main():
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_robots,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_pinned_env_cfg_entry_point",
    )
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.forward_speed, args_cli.forward_speed)
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Checkpoint: {resume_path}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    num_rows = env_cfg.scene.terrain.terrain_generator.num_rows
    rows = args_cli.rows if args_cli.rows is not None else list(range(num_rows))
    results = []
    for terrain_type in args_cli.types:
        # every row of a flat column is the same plane, so flat is run once (row 0)
        for row in ([0] if terrain_type == "flat" else rows):
            rec = run_cell(env, policy, terrain_type, row, args_cli.num_robots)
            lo, hi = row_param_range(env_cfg, terrain_type, row)
            results.append(
                {
                    "terrain": terrain_type,
                    "row": row,
                    "param_lo": lo,
                    "param_hi": hi,
                    "n": args_cli.num_robots,
                    "success_rate": 1.0 - rec["fell"].mean().item(),
                    "mean_distance_m": rec["distance"].mean().item(),
                    "mean_path_length_m": rec["path_length"].mean().item(),
                    "mean_joint_pos_limit_steps": rec["joint_pos_limit_steps"].mean().item(),
                    "mean_joint_vel_limit_steps": rec["joint_vel_limit_steps"].mean().item(),
                    "mean_joint_limit_steps": rec["joint_limit_steps"].mean().item(),
                    "mean_contact_steps": rec["contact_steps"].mean().item(),
                    "mean_episode_steps": rec["episode_steps"].mean().item(),
                }
            )
            r = results[-1]
            print(f"[sweep] {terrain_type} row {row}: success {r['success_rate']:.2f}, distance {r['mean_distance_m']:.2f} m")

    # tables (one per type)
    units = {"stairs": "step height (cm)", "ramp": "slope (deg)", "flat": "-"}
    for terrain_type in args_cli.types:
        cells = [r for r in results if r["terrain"] == terrain_type]
        print(f"\n=== {terrain_type}  ({args_cli.num_robots} robots/row, vx={args_cli.forward_speed} m/s, 20 s episode) ===")
        print(f"{'row':>3} {units[terrain_type]:>17} {'success':>8} {'dist(m)':>8} {'path(m)':>8} "
              f"{'posLim':>7} {'velLim':>7} {'anyLim':>7} {'contact':>8} {'steps':>7}")
        for r in cells:
            scale = 100.0 if terrain_type == "stairs" else 1.0
            prm = "-" if terrain_type == "flat" else f"{r['param_lo'] * scale:.1f}-{r['param_hi'] * scale:.1f}"
            print(f"{r['row']:>3} {prm:>17} {r['success_rate']:>8.2f} {r['mean_distance_m']:>8.2f} "
                  f"{r['mean_path_length_m']:>8.2f} {r['mean_joint_pos_limit_steps']:>7.1f} "
                  f"{r['mean_joint_vel_limit_steps']:>7.1f} {r['mean_joint_limit_steps']:>7.1f} "
                  f"{r['mean_contact_steps']:>8.1f} {r['mean_episode_steps']:>7.0f}")

    csv_path = args_cli.csv
    if csv_path is None:
        run = os.path.basename(os.path.dirname(resume_path))
        csv_path = os.path.join("outputs", f"row_sweep_{run}_{os.path.splitext(os.path.basename(resume_path))[0]}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(results)
    print(f"\n[INFO] Wrote {csv_path}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
