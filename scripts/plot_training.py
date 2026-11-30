"""Plot a terrain-curriculum curve over training iterations (TensorBoard event files), one line per variant.

Seeds of a variant are averaged (band = min/max across seeds). With --reach, also prints for every run the first
iteration at which the curve reached that value ("time to reach it").

Needs `pip install tensorboard matplotlib`. Usage:
    python scripts/plot_training.py --tag stairs/level_mean --reach 4 --out outputs/report/stairs_level_vs_iter.png \
        --run Baseline=logs/rsl_rl/safeloco_g1_baseline_v1/<run_seed0> --run Baseline=logs/rsl_rl/safeloco_g1_baseline_v1/<run_seed1> \
        --run HardGate=logs/rsl_rl/safeloco_g1_hardgate_v1/<run_seed0>
Tags (under Curriculum/terrain_levels/): mean, stairs/level_mean, stairs/level_max, ramp/level_mean,
frac_blocked, frac_far, stairs/ep_joint_pos_limit_steps, ...
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

COLORS = {"Baseline": "#444444", "RewardPenalty": "#1f77b4", "HardGate": "#d62728", "SoftScore": "#2ca02c", "Adaptive": "#9467bd"}


def read(run_dir: Path, tag: str):
    ev = sorted(run_dir.glob("events.out.tfevents.*"))
    if not ev:
        raise SystemExit(f"no event file in {run_dir}")
    acc = EventAccumulator(str(ev[-1]), size_guidance={"scalars": 0})
    acc.Reload()
    have = acc.Tags()["scalars"]
    if tag not in have:
        raise SystemExit(f"tag {tag} not in {run_dir}; terrain tags: {[t for t in have if 'terrain' in t][:10]}")
    pts = acc.Scalars(tag)
    return np.array([p.step for p in pts]), np.array([p.value for p in pts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="VARIANT=run_dir (repeat per run/seed)")
    ap.add_argument("--tag", default="stairs/level_mean", help="suffix after Curriculum/terrain_levels/")
    ap.add_argument("--reach", type=float, default=None, help="report first iteration where the curve reaches this value")
    ap.add_argument("--out", default="outputs/report/terrain_level_vs_iter.png")
    a = ap.parse_args()
    full = f"Curriculum/terrain_levels/{a.tag}"
    runs = defaultdict(list)
    for item in a.run:
        v, d = item.split("=", 1)
        runs[v].append(read(Path(d), full))
    fig, ax = plt.subplots(figsize=(6, 4))
    for v, curves in runs.items():
        n = min(len(s) for s, _ in curves)
        steps = curves[0][0][:n]
        vals = np.stack([y[:n] for _, y in curves])
        ax.plot(steps, vals.mean(0), color=COLORS.get(v), label=f"{v} (n={len(curves)})")
        ax.fill_between(steps, vals.min(0), vals.max(0), color=COLORS.get(v), alpha=0.15, lw=0)
        if a.reach is not None:
            for i, (s, y) in enumerate(curves):
                hit = int(s[np.argmax(y >= a.reach)]) if (y >= a.reach).any() else None
                print(f"{v} run {i}: first iteration with {a.tag} >= {a.reach}: {hit}")
    ax.set_xlabel("iteration")
    ax.set_ylabel(a.tag)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print(f"[INFO] wrote {a.out}")


if __name__ == "__main__":
    main()
