"""Build results/: training-curve CSVs and plots from TensorBoard logs, sweep tables and plots, summary tables.

Reads results/runs.txt (which runs to include) and results/sweeps/<Variant>_s<seed>.csv (row_sweep output).
Writes:
    results/curves/<Variant>_s<seed>.csv     selected training curves, one row per iteration (resumed runs stitched)
    results/plots/train_*.png                curves over training, one line per variant
    results/plots/*_vs_level.png, pareto.png sweep plots (via scripts/aggregate_sweeps.py)
    results/tables/summary_overall.csv, summary_by_row.csv, training_final.csv, summary.md

Does not need Isaac Lab. Run from the repo root:
    uv run --with pandas --with scipy --with matplotlib --with tensorboard python scripts/build_results.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_sweeps as agg  # noqa: E402

RES = ROOT / "results"
C = "Curriculum/terrain_levels/"
# column name in the curves CSV -> TensorBoard tag
TAGS = {
    "level_mean": C + "mean",
    "stairs_level": C + "stairs/level_mean",
    "ramp_level": C + "ramp/level_mean",
    "flat_level": C + "flat/level_mean",
    "frac_far": C + "frac_far",
    "frac_blocked": C + "frac_blocked",
    "stairs_jl_steps": C + "stairs/ep_joint_pos_limit_steps",
    "ramp_jl_steps": C + "ramp/ep_joint_pos_limit_steps",
    "stairs_contact_steps": C + "stairs/ep_contact_steps",
    "ramp_contact_steps": C + "ramp/ep_contact_steps",
    "stairs_fell": C + "stairs/ep_fell",
    "ramp_fell": C + "ramp/ep_fell",
    "cmd_level": "Curriculum/lin_vel_cmd_levels",
    "episode_length": "Train/mean_episode_length",
    "mean_reward": "Train/mean_reward",
    "track_lin_vel": "Episode_Reward/track_lin_vel_xy",
}
# plots over training: (file name, title, y label, [(curve column, line style)])
TRAIN_PLOTS = [
    ("train_terrain_level_stairs", "Stairs: mean terrain level", "terrain level (row)", [("stairs_level", "-")]),
    ("train_terrain_level_ramp", "Ramp: mean terrain level", "terrain level (row)", [("ramp_level", "-")]),
    ("train_terrain_level_flat", "Flat: mean terrain level", "terrain level (row)", [("flat_level", "-")]),
    ("train_joint_limit_steps", "Joint-limit steps per episode (solid stairs, dashed ramp)", "steps / 1000-step episode",
     [("stairs_jl_steps", "-"), ("ramp_jl_steps", "--")]),
    ("train_contact_steps", "Undesired-contact steps per episode (solid stairs, dashed ramp)", "steps / episode",
     [("stairs_contact_steps", "-"), ("ramp_contact_steps", "--")]),
    ("train_fall_rate", "Fraction of episodes ending in a fall (solid stairs, dashed ramp)", "fraction",
     [("stairs_fell", "-"), ("ramp_fell", "--")]),
    ("train_episode_length", "Mean episode length", "steps (max 1000)", [("episode_length", "-")]),
    ("train_tracking_reward", "Velocity-tracking reward (track_lin_vel_xy)", "reward per episode", [("track_lin_vel", "-")]),
    ("train_gate_blocked", "Safety gate: fraction of resets far enough for Baseline (dashed) / refused by the gate (solid)",
     "fraction of resetting envs", [("frac_blocked", "-"), ("frac_far", "--")]),
]
SMOOTH = 101  # iterations, centred rolling mean for plots (CSV keeps raw values)


def parse_runs():
    runs = []
    for line in (RES / "runs.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        variant, seed, rest = line.split(maxsplit=2)
        runs.append((variant, int(seed), [ROOT / p.strip() for p in rest.split("+")]))
    return runs


def read_curves(dirs):
    """One DataFrame indexed by iteration; a later (resumed) folder overrides an earlier one from its first step on."""
    out = None
    for d in dirs:
        ev = sorted(d.glob("events.out.tfevents.*"))
        if not ev:
            raise SystemExit(f"no event file in {d}")
        acc = EventAccumulator(str(ev[-1]), size_guidance={"scalars": 0})
        acc.Reload()
        have = set(acc.Tags()["scalars"])
        cols = {}
        for name, tag in TAGS.items():
            if tag in have:
                s = pd.Series({e.step: e.value for e in acc.Scalars(tag)})
                cols[name] = s[~s.index.duplicated(keep="last")]
        df = pd.DataFrame(cols).sort_index()
        out = df if out is None else pd.concat([out[out.index < df.index.min()], df])
    out.index.name = "iteration"
    return out


def plot_training(curves, outdir):
    for fname, title, ylabel, series in TRAIN_PLOTS:
        if not any(col in df for df in curves.values() for col, _ in series):
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for (variant, seed), df in curves.items():
            for col, ls in series:
                if col not in df:
                    continue
                y = df[col].rolling(SMOOTH, center=True, min_periods=1).mean()
                label = variant if ls == "-" else None
                ax.plot(df.index, y, ls, color=agg.COLORS.get(variant), lw=1.4, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("training iteration")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / f"{fname}.png", dpi=160)
        plt.close(fig)


def md_table(df, floatfmt=".2f"):
    cols = list(df.columns)
    fmt = lambda v: (f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    plots, tables, curves_dir = RES / "plots", RES / "tables", RES / "curves"
    for d in (plots, tables, curves_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---- training curves ----
    curves = {}
    for variant, seed, dirs in parse_runs():
        df = read_curves(dirs)
        df.to_csv(curves_dir / f"{variant}_s{seed}.csv")
        curves[(variant, seed)] = df
        print(f"[curves] {variant} s{seed}: {len(df)} iterations from {len(dirs)} folder(s)")
    plot_training(curves, plots)
    final = []
    for (variant, seed), df in curves.items():
        last = df[df.index >= df.index.max() - 99].mean()  # mean of the last 100 iterations
        final.append({"variant": variant, "seed": seed, "iterations": int(df.index.max()) + 1,
                      **{k: last.get(k, np.nan) for k in ("stairs_level", "ramp_level", "flat_level", "stairs_jl_steps",
                                                          "ramp_jl_steps", "stairs_contact_steps", "stairs_fell",
                                                          "frac_far", "frac_blocked", "episode_length")}})
    final = pd.DataFrame(final)
    final.to_csv(tables / "training_final.csv", index=False)

    # ---- sweeps (final checkpoint) ----
    df = agg.load(RES / "sweeps")
    summ = agg.summarize(df)
    summ.to_csv(tables / "summary_by_row.csv", index=False)
    per_seed = df[df.terrain != "flat"].groupby(["variant", "terrain", "seed"])[agg.METRICS].mean().reset_index()
    overall = agg.summarize(per_seed.assign(row=-1)).drop(columns="row")
    overall.to_csv(tables / "summary_overall.csv", index=False)
    agg.plot_by_row(summ, plots)
    agg.plot_pareto(df, plots)

    # ---- markdown tables for the README ----
    ov = overall[["variant", "terrain", "distance", "jl_per_m", "contact_per_m", "fall_rate", "n_seeds"]]
    md = ["## Final checkpoint (row_sweep, mean over rows 0-9)", "", md_table(ov, ".3f"), "",
          "## End of training (mean of the last 100 iterations)", "", md_table(final), ""]
    (tables / "summary.md").write_text("\n".join(md))
    print(ov.round(3).to_string(index=False))
    print(final.round(3).to_string(index=False))
    print(f"[done] wrote {RES}")


if __name__ == "__main__":
    main()
