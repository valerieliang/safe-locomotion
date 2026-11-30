"""Aggregate row_sweep CSVs across training seeds and variants; write summary tables and the key plots.

Input files are named ``<variant>_s<seed>.csv`` (e.g. outputs/sweeps/S1_s2.csv), produced by scripts/row_sweep.py.
Unit of replication is the training seed (11_terrain_spec.md section 9): cells are first reduced per seed, then
mean and 95 % t-interval are taken across seeds.

Metrics per (variant, terrain, row):
    fall_rate            1 - success_rate
    jl_per_m             mean joint-limit steps / mean path length
    contact_per_m        mean contact steps / mean path length
    distance             mean distance walked (m)   (capability proxy; the sweep commands a constant 0.5 m/s)
NOTE: row_sweep averages over ALL robots, including fallen ones, whereas 11_terrain_spec.md section 8 excludes fallen
episodes from per-meter rates. Use this for quick comparison; official numbers need the per-episode harness.

Usage:
    python scripts/aggregate_sweeps.py --indir outputs/sweeps --outdir outputs/report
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

ORDER = ["Baseline", "RewardPenalty", "HardGate", "SoftScore", "Adaptive"]
COLORS = {"Baseline": "#444444", "RewardPenalty": "#1f77b4", "HardGate": "#d62728", "SoftScore": "#2ca02c", "Adaptive": "#9467bd"}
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


def plot_by_row(summ: pd.DataFrame, outdir: Path):
    ylabels = {
        "jl_per_m": "joint-limit steps per metre",
        "contact_per_m": "undesired-contact steps per metre",
        "fall_rate": "fall rate",
        "distance": "distance walked in 20 s (m)",
    }
    types = [t for t in ("stairs", "ramp") if t in set(summ["terrain"])]
    for metric, ylabel in ylabels.items():
        fig, axes = plt.subplots(1, len(types), figsize=(5.5 * len(types), 4), squeeze=False)
        for ax, t in zip(axes[0], types):
            for v in variants_in(summ):
                s = summ[(summ.variant == v) & (summ.terrain == t)].sort_values("row")
                if s.empty:
                    continue
                half = s[metric + "_ci"].fillna(0)
                ax.plot(s["row"], s[metric], marker="o", ms=3, color=COLORS.get(v), label=v)
                ax.fill_between(s["row"], s[metric] - half, s[metric] + half, color=COLORS.get(v), alpha=0.15, lw=0)
            ax.set_title(t)
            ax.set_xlabel("terrain level (row)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        axes[0][0].legend()
        fig.tight_layout()
        fig.savefig(outdir / f"{metric}_vs_level.png", dpi=160)
        plt.close(fig)


def plot_pareto(df: pd.DataFrame, outdir: Path):
    """Capability (distance, higher is better) vs safety (joint-limit steps per metre, lower is better).

    Each seed is first averaged over all stairs+ramp rows; points are means over seeds with 95 % CI bars."""
    per_seed = (
        df[df.terrain.isin(["stairs", "ramp"])].groupby(["variant", "seed"])[["distance", "jl_per_m"]].mean().reset_index()
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    for v in variants_in(per_seed):
        g = per_seed[per_seed.variant == v]
        dx, dxc, _ = ci(g["distance"])
        jy, jyc, _ = ci(g["jl_per_m"])
        ax.errorbar(dx, jy, xerr=0 if np.isnan(dxc) else dxc, yerr=0 if np.isnan(jyc) else jyc, fmt="o",
                    color=COLORS.get(v), capsize=3, label=v)
        ax.annotate(v, (dx, jy), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_xlabel("capability: mean distance walked (m), higher is better")
    ax.set_ylabel("joint-limit steps per metre, lower is better")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "pareto.png", dpi=160)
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
    print(f"seeds per variant: {df.groupby('variant')['seed'].nunique().to_dict()}")
    print(overall.drop(columns="row").round(3).to_string(index=False))
    print(f"[INFO] wrote tables and plots to {out}")


if __name__ == "__main__":
    main()
