"""Aggregate row_sweep CSVs across training seeds and variants; write summary tables and the key plots.

The study asks how far changing ONLY the promotion rule can go, so every figure groups the runs the same way:
control (Baseline, distance-only promotion), the curriculum-only rules under test (HardGate, SoftScore, Adaptive)
and a reward-change reference (RewardPenalty), which is drawn apart and is not a competing curriculum.

Input files are named ``<variant>_s<seed>.csv`` (e.g. outputs/sweeps/HardGate_s2.csv), produced by scripts/row_sweep.py.
Unit of replication is the training seed (docs/reference/terrain_spec.md section 9): cells are first reduced per seed, then
mean and 95 % t-interval are taken across seeds.

Metrics per (variant, terrain, row):
    fall_rate            1 - success_rate
    jl_per_m             mean joint-limit steps / mean path length
    contact_per_m        mean contact steps / mean path length
    distance             mean distance walked (m)   (capability proxy; the sweep commands a constant 0.5 m/s)
NOTE: row_sweep averages over ALL robots, including fallen ones, whereas terrain_spec.md section 8 excludes fallen
episodes from per-meter rates. Use this for quick comparison; official numbers need the per-episode harness.

Usage:
    python scripts/analysis/aggregate_sweeps.py --indir outputs/sweeps --outdir outputs/report
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CONTROL = "Baseline"
RULES = ["HardGate", "SoftScore", "Adaptive"]  # curriculum-only changes: what is being tested
REFERENCE = "RewardPenalty"  # changes the reward, not the curriculum
ORDER = [CONTROL, *RULES, REFERENCE]
STYLE = {
    CONTROL: dict(color="#191919", ls="-", lw=2.2, marker="o"),
    "HardGate": dict(color="#257de0", ls="-", lw=1.6, marker="s"),
    "SoftScore": dict(color="#f47230", ls="-", lw=1.6, marker="^"),
    "Adaptive": dict(color="#00b894", ls="-", lw=1.6, marker="D"),
    REFERENCE: dict(color="#8a8a8a", ls="--", lw=1.6, marker="x"),
}
LABELS = {
    CONTROL: "Control: distance only (Baseline)",
    "HardGate": "Curriculum only: hard gate",
    "SoftScore": "Curriculum only: soft score",
    "Adaptive": "Curriculum only: level-scaled gate",
    REFERENCE: "Reference: reward changed, 10x penalty",
}
METRICS = ["fall_rate", "jl_per_m", "contact_per_m", "distance"]


def load(indir: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(indir.glob("*.csv")):
        m = re.fullmatch(r"([A-Za-z0-9]+)_s(\d+)", f.stem)
        if not m:
            print(f"[skip] {f.name}: expected <variant>_s<seed>.csv")
            continue
        df = pd.read_csv(f)
        df["variant"], df["seed"] = m.group(1), int(m.group(2))
        frames.append(df)
    if not frames:
        raise SystemExit(f"no <variant>_s<seed>.csv files in {indir}")
    df = pd.concat(frames, ignore_index=True)
    df["fall_rate"] = 1.0 - df["success_rate"]
    path = df["mean_path_length_m"].where(df["mean_path_length_m"] > 0)  # undefined, not zero, with no movement
    df["jl_per_m"] = df["mean_joint_limit_steps"] / path
    df["contact_per_m"] = df["mean_contact_steps"] / path
    df["distance"] = df["mean_distance_m"]
    return df


def ci(x):
    """(mean, 95 % t half-width, n) of a series; half-width is NaN for n < 2."""
    x = pd.Series(x).dropna().to_numpy(float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    if n == 1:
        return x[0], np.nan, 1
    return x.mean(), stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n), n


def summarize(df: pd.DataFrame, by=("variant", "terrain", "row")) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(list(by)):
        rec = dict(zip(by, key))
        for m in METRICS:
            mean, half, n = ci(g[m])
            rec[m], rec[m + "_ci"], rec["n_seeds"] = mean, half, n
        rows.append(rec)
    return pd.DataFrame(rows)


def variants_in(df):
    present = set(df["variant"])
    return [v for v in ORDER if v in present] + sorted(present - set(ORDER))


def footnote(fig, n_seeds: int, extra: str = ""):
    text = f"{n_seeds} training seed{'s' if n_seeds != 1 else ''} per variant"
    text += " (no confidence intervals)" if n_seeds == 1 else " (95 % t-intervals)"
    fig.text(0.995, 0.005, text + extra, ha="right", va="bottom", fontsize=8, color="#666666")


def legend_below(fig, ax, ncol: int = 3):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=ncol, frameon=False, fontsize=9)


def style_axes(ax):
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def plot_by_row(summ: pd.DataFrame, outdir: Path):
    specs = {
        "jl_per_m": ("Joint-limit steps per metre walked", "steps / m (lower is safer)", 1),
        "contact_per_m": ("Undesired-contact steps per metre walked", "steps / m (lower is safer)", 1),
        "fall_rate": ("Falls", "% of robots that fell (lower is safer)", 100),
        "distance": ("Distance walked in 20 s", "metres (higher is better)", 1),
    }
    types = [t for t in ("stairs", "ramp") if t in set(summ["terrain"])]
    n = int(summ["n_seeds"].min())
    for metric, (title, ylabel, scale) in specs.items():
        fig, axes = plt.subplots(1, len(types), figsize=(5.5 * len(types), 4.6), squeeze=False, sharey=True)
        for ax, t in zip(axes[0], types):
            for v in variants_in(summ):
                s = summ[(summ.variant == v) & (summ.terrain == t)].sort_values("row")
                if s.empty:
                    continue
                st = STYLE.get(v, {})
                y, half = s[metric] * scale, s[metric + "_ci"].fillna(0) * scale
                ax.plot(s["row"], y, ms=4, label=LABELS.get(v, v), zorder=3 if v == CONTROL else 2, **st)
                ax.fill_between(s["row"], y - half, y + half, color=st.get("color"), alpha=0.15, lw=0)
            ax.set_title(t, fontsize=10)
            ax.set_xlabel("terrain level (row 0 easiest, 9 hardest)")
            style_axes(ax)
        axes[0][0].set_ylabel(ylabel)
        fig.suptitle(f"{title}, by terrain level", fontsize=12)
        legend_below(fig, axes[0][0])
        footnote(fig, n)
        fig.tight_layout(rect=(0, 0.15, 1, 1))
        fig.savefig(outdir / f"{metric}_vs_level.png", dpi=160)
        plt.close(fig)


def plot_pareto(df: pd.DataFrame, outdir: Path):
    """Capability (distance, higher is better) vs safety (joint-limit steps per metre, lower is better).

    Each seed is first averaged over all stairs+ramp rows; points are means over seeds with 95 % CI bars.
    Arrows start at the control, so each shows what one change did."""
    per_seed = (
        df[df.terrain.isin(["stairs", "ramp"])].groupby(["variant", "seed"])[["distance", "jl_per_m"]].mean().reset_index()
    )
    mean = per_seed.groupby("variant")[["distance", "jl_per_m"]].mean()
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    for v in variants_in(per_seed):
        g = per_seed[per_seed.variant == v]
        dx, dxc, _ = ci(g["distance"])
        jy, jyc, _ = ci(g["jl_per_m"])
        st = STYLE.get(v, {})
        ax.errorbar(dx, jy, xerr=None if np.isnan(dxc) else dxc, yerr=None if np.isnan(jyc) else jyc, fmt=st.get("marker", "o"),
                    color=st.get("color"), ms=9, mew=2, capsize=3, label=LABELS.get(v, v), zorder=3)
        if v != CONTROL and CONTROL in mean.index:
            ax.annotate("", xy=(dx, jy), xytext=tuple(mean.loc[CONTROL]), zorder=2,
                        arrowprops=dict(arrowstyle="->", color=st.get("color"), ls=st.get("ls", "-"), lw=1.2,
                                        shrinkA=7, shrinkB=7))
        ax.annotate(v, (dx, jy), textcoords="offset points", xytext=(9, -3), fontsize=9)
    if CONTROL in mean.index:
        ax.axhline(mean.loc[CONTROL, "jl_per_m"], color="#191919", lw=0.8, ls=":", zorder=1)
    ax.margins(x=0.12, y=0.08)
    ax.set_xlabel("capability: mean distance walked in 20 s (m), higher is better")
    ax.set_ylabel("joint-limit steps per metre, lower is safer")
    style_axes(ax)
    fig.suptitle("What each single change did, relative to the control", fontsize=12)
    ax.set_title("stairs and ramp, rows 0-9 averaged", fontsize=9, color="#666666")
    legend_below(fig, ax, ncol=2)
    footnote(fig, int(per_seed.groupby("variant").size().min()))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(outdir / "safety_vs_capability.png", dpi=160)
    plt.close(fig)


def plot_limits(df: pd.DataFrame, levels: pd.DataFrame | None, outdir: Path):
    """Headline figure: every outcome per variant against the control, with the reward reference set apart.

    ``levels`` (optional) has columns variant, stairs_level, ramp_level (end of training)."""
    per_seed = df[df.terrain.isin(["stairs", "ramp"])].groupby(["variant", "terrain", "seed"])[METRICS].mean().reset_index()
    cols = [("jl_per_m", "Joint-limit steps / m\nlower is safer", 1, "{:.1f}"),
            ("contact_per_m", "Contact steps / m\nlower is safer", 1, "{:.3f}"),
            ("fall_rate", "Fall rate (%)\nlower is safer", 100, "{:.1f}"),
            ("distance", "Distance in 20 s (m)\nhigher is better", 1, "{:.1f}")]
    if levels is not None:
        cols.append(("level", "Terrain level reached\nin training", 1, "{:.1f}"))
    variants = variants_in(per_seed)
    ypos = {v: i + (0.8 if v == REFERENCE else 0) for i, v in enumerate(variants)}
    fig, axes = plt.subplots(2, len(cols), figsize=(2.55 * len(cols) + 2.0, 6.4), sharey=True, sharex="col")
    for r, terrain in enumerate(("stairs", "ramp")):
        for c, (metric, title, scale, fmt) in enumerate(cols):
            ax = axes[r][c]
            for v in variants:
                if metric == "level":
                    vals = levels[levels.variant == v][f"{terrain}_level"]
                else:
                    vals = per_seed[(per_seed.variant == v) & (per_seed.terrain == terrain)][metric]
                x, half, _ = ci(vals * scale)
                st = STYLE.get(v, {})
                ax.barh(ypos[v], x, height=0.66, color=st.get("color"), alpha=0.45 if v == REFERENCE else 1,
                        xerr=None if np.isnan(half) else half)
                ax.annotate(fmt.format(x), (x, ypos[v]), textcoords="offset points", xytext=(3, 0), va="center", fontsize=8)
                if v == CONTROL:
                    ax.axvline(x, color="#191919", lw=0.9, ls=":", zorder=0)
            if REFERENCE in ypos:
                ax.axhline(ypos[REFERENCE] - 0.9, color="#bbbbbb", lw=0.8)
            if r == 0:
                ax.set_title(title, fontsize=9.5)
            ax.margins(x=0.22)
            ax.set_xlim(left=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8, length=0)
        axes[r][0].set_yticks(list(ypos.values()), [LABELS.get(v, v) for v in variants])
        axes[r][-1].yaxis.set_label_position("right")
        axes[r][-1].set_ylabel(terrain, fontsize=11)
    axes[0][0].invert_yaxis()
    fig.suptitle("How far does changing only the promotion rule go?  (reward and PPO settings unchanged)", fontsize=12.5)
    footnote(fig, int(per_seed.groupby(["variant", "terrain"]).size().min()),
             "; final checkpoint, rows 0-9 averaged, training terrain; dotted line = control")
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    fig.savefig(outdir / "curriculum_limits.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="outputs/sweeps")
    ap.add_argument("--outdir", default="outputs/report")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = load(Path(a.indir))
    summ = summarize(df)
    summ.to_csv(out / "summary_by_row.csv", index=False)
    # overall per variant/terrain: rows are averaged within each seed first, then across seeds
    per_seed = df[df.terrain != "flat"].groupby(["variant", "terrain", "seed"])[METRICS].mean().reset_index()
    overall = summarize(per_seed.assign(row=-1))
    overall.to_csv(out / "summary_overall.csv", index=False)
    plot_by_row(summ, out)
    plot_pareto(df, out)
    plot_limits(df, None, out)
    print(f"seeds per variant: {df.groupby('variant')['seed'].nunique().to_dict()}")
    print(overall.drop(columns="row").round(3).to_string(index=False))
    print(f"[INFO] wrote tables and plots to {out}")


if __name__ == "__main__":
    main()
