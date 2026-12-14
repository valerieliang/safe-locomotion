"""Build results/: figures and summary tables for the curriculum-limits study.

Reads results/data/runs.txt (which runs to include) and results/data/sweeps/<Variant>_s<seed>.csv (row_sweep output).
Training curves come from the runs' TensorBoard logs when present, otherwise from the committed curve CSVs.
Writes:
    results/data/curves/<Variant>_s<seed>.csv  selected training curves (only when read from TensorBoard)
    results/data/tables/                       summary_overall.csv, summary_by_row.csv, training_final.csv, summary.md
    results/figures/summary/                   headline figure and safety-vs-capability
    results/figures/by_terrain_row/            final checkpoint, one figure per metric
    results/figures/training/                  curves over training

Does not need Isaac Lab. Run from the repo root:
    uv run --with pandas --with scipy --with matplotlib --with tensorboard python scripts/analysis/build_results.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_sweeps as agg  # noqa: E402

RES = ROOT / "results"
DATA = RES / "data"
FIG = RES / "figures"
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
# plots over training: (file name, title, y label, [(panel title, curve column)])
TRAIN_PLOTS = [
    ("terrain_level", "Curriculum progress: mean terrain level", "terrain level (row)",
     [("stairs", "stairs_level"), ("ramp", "ramp_level"), ("flat", "flat_level")]),
    ("joint_limit_steps", "Joint-limit steps per episode, at each robot's own level", "steps per episode",
     [("stairs", "stairs_jl_steps"), ("ramp", "ramp_jl_steps")]),
    ("contact_steps", "Undesired-contact steps per episode, at each robot's own level", "steps per episode",
     [("stairs", "stairs_contact_steps"), ("ramp", "ramp_contact_steps")]),
    ("fall_rate", "Episodes ending in a fall, at each robot's own level", "fraction",
     [("stairs", "stairs_fell"), ("ramp", "ramp_fell")]),
    ("length_and_tracking", "Survival and velocity tracking", "",
     [("episode length (steps, max 1000)", "episode_length"), ("tracking reward", "track_lin_vel")]),
    ("gate_activity", "Did the rules bite? Share of far-enough robots that a rule refused to promote", "share refused",
     [("all terrain types", "gate_refused")]),
]
SMOOTH = 101  # iterations, centred rolling mean for plots (CSV keeps raw values)


def parse_runs():
    runs = []
    for line in (DATA / "runs.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        variant, seed, rest = line.split(maxsplit=2)
        runs.append((variant, int(seed), [ROOT / p.strip() for p in rest.split("+")]))
    return runs


def read_curves(dirs):
    """One DataFrame indexed by iteration; a later (resumed) folder overrides an earlier one from its first step on."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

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
    n_seeds = min(sum(v == variant for v, _ in curves) for variant, _ in curves)
    for fname, title, ylabel, panels in TRAIN_PLOTS:
        fig, axes = plt.subplots(1, len(panels), figsize=(max(7.5, 4.6 * len(panels)), 4.6), squeeze=False)
        for ax, (panel, col) in zip(axes[0], panels):
            for variant in agg.ORDER:
                for (v, seed), df in curves.items():
                    if v != variant:
                        continue
                    if col == "gate_refused":
                        if "frac_blocked" not in df:
                            continue
                        smooth = df[["frac_blocked", "frac_far"]].rolling(SMOOTH, center=True, min_periods=1).mean()
                        y = smooth["frac_blocked"] / smooth["frac_far"].where(smooth["frac_far"] > 0.01)
                    else:
                        y = df[col].rolling(SMOOTH, center=True, min_periods=1).mean()
                    st = {k: val for k, val in agg.STYLE[v].items() if k != "marker"}
                    ax.plot(df.index, y, label=agg.LABELS[v] if seed == min(s for w, s in curves if w == v) else None,
                            zorder=3 if v == agg.CONTROL else 2, **st)
            ax.set_title(panel, fontsize=10)
            ax.set_xlabel("training iteration")
            agg.style_axes(ax)
        axes[0][0].set_ylabel(ylabel)
        fig.suptitle(title, fontsize=12)
        agg.legend_below(fig, axes[0][0])
        agg.footnote(fig, n_seeds, f"; {SMOOTH}-iteration rolling mean")
        fig.tight_layout(rect=(0, 0.15, 1, 1))
        fig.savefig(outdir / f"{fname}.png", dpi=160)
        plt.close(fig)


def md_table(df, floatfmt=".2f"):
    cols = list(df.columns)
    fmt = lambda v: (f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    tables, curves_dir = DATA / "tables", DATA / "curves"
    summary_fig, row_fig, train_fig = FIG / "summary", FIG / "by_terrain_row", FIG / "training"
    for d in (tables, curves_dir, summary_fig, row_fig, train_fig):
        d.mkdir(parents=True, exist_ok=True)

    # ---- training curves ----
    curves = {}
    for variant, seed, dirs in parse_runs():
        csv = curves_dir / f"{variant}_s{seed}.csv"
        if all(d.is_dir() for d in dirs):
            df = read_curves(dirs)
            df.to_csv(csv)
            source = f"{len(dirs)} run folder(s)"
        elif csv.exists():
            df = pd.read_csv(csv, index_col="iteration")
            source = "committed CSV (run folder not on this machine)"
        else:
            raise SystemExit(f"neither the run folders nor {csv} exist")
        curves[(variant, seed)] = df
        print(f"[curves] {variant} s{seed}: {len(df)} iterations from {source}")
    plot_training(curves, train_fig)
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
    df = agg.load(DATA / "sweeps")
    summ = agg.summarize(df)
    summ.to_csv(tables / "summary_by_row.csv", index=False)
    per_seed = df[df.terrain != "flat"].groupby(["variant", "terrain", "seed"])[agg.METRICS].mean().reset_index()
    overall = agg.summarize(per_seed.assign(row=-1)).drop(columns="row")
    overall.to_csv(tables / "summary_overall.csv", index=False)
    agg.plot_by_row(summ, row_fig)
    agg.plot_pareto(df, summary_fig)
    agg.plot_limits(df, final, summary_fig)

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
