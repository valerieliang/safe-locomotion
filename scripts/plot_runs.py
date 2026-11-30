"""Static PNG plots of one or more training runs, for the report (Baseline vs RewardPenalty vs HardGate is one command).

Reads the runs' TensorBoard event files read-only (EventAccumulator), CPU only (no simulator, no torch, no GPU).
Works on runs still in progress (curves stop at the last logged iteration) and on old Baseline-v0 runs: tags a run did not
log (e.g. the per-terrain-type curriculum/safety tags before Baseline-v1) are skipped and listed at the end, not an error.

Chart groups match the CUSTOM SCALARS dashboard written by scripts/tb_layout.py.
One run: one color per line (flat / stairs / ramp each get their own line).
Several runs: one color per run; per-type lines are told apart by line style (flat solid, stairs dashed, ramp dotted).

Usage (from the repo root):
    python scripts/plot_runs.py logs/rsl_rl/safeloco_g1_baseline_v1/<run>
    python scripts/plot_runs.py <runBaseline> <runRewardPenalty> <runHardGate> --labels Baseline RewardPenalty HardGate
    python scripts/plot_runs.py <run> --smooth 50 --out plots/b0_final       # heavier smoothing, chosen folder
    python scripts/plot_runs.py <run> --smooth 1 --no-raw                     # no smoothing / no faint raw curve
"""

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tb_layout import EXCLUDED_TERMS, POSITIVE_TERMS, SAFETY_KEYS, TERRAIN_TYPES, TL  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

# Validated categorical palette (fixed order, never cycled past 8; see the dataviz reference palette).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TYPE_COLOR = {"flat": PALETTE[0], "stairs": PALETTE[1], "ramp": PALETTE[2], "overall": INK2}
STYLES = ["-", "--", ":", "-."]
TYPE_STYLE = {"flat": "-", "stairs": "--", "ramp": ":", "overall": "-."}


# ---------------------------------------------------------------------------------------------------------------- data
@dataclass
class Run:
    path: Path
    label: str
    scalars: dict = field(default_factory=dict)  # tag -> (steps, values)

    @property
    def last_iter(self):
        return max((int(s[-1]) for s, _ in self.scalars.values() if len(s)), default=-1)


def load_run(path: Path, label: str) -> Run:
    if not any(path.glob("events.out.tfevents.*")):
        raise SystemExit(f"No TensorBoard event file in {path}")
    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})  # 0 = keep every point
    ea.Reload()
    run = Run(path, label)
    for tag in ea.Tags()["scalars"]:
        if tag.endswith("/time"):  # rsl_rl's wall-time x-axis duplicates; x-axis here is iteration
            continue
        ev = ea.Scalars(tag)
        steps = np.array([e.step for e in ev], dtype=np.int64)
        vals = np.array([e.value for e in ev], dtype=np.float64)
        order = np.argsort(steps, kind="stable")
        steps, vals = steps[order], vals[order]
        keep = np.append(steps[1:] != steps[:-1], True)  # duplicate steps (resumed runs): keep the last value
        run.scalars[tag] = (steps[keep], vals[keep])
    return run


def smooth(values, window):
    """Trailing moving average over `window` logged points (shorter window at the start). window<=1: unchanged."""
    if window <= 1 or len(values) < 2:
        return values
    c = np.cumsum(np.insert(values, 0, 0.0))
    idx = np.arange(1, len(values) + 1)
    lo = np.maximum(idx - window, 0)
    return (c[idx] - c[lo]) / (idx - lo)


# ------------------------------------------------------------------------------------------------------------- layout
@dataclass
class Series:
    label: str
    tags: tuple  # candidate tags, first one present in a run is used (handles v0 vs v1 renames)
    kind: str = "generic"  # "flat"/"stairs"/"ramp"/"overall" for terrain lines (fixed colors/styles)


@dataclass
class Panel:
    title: str
    ylabel: str
    series: list
    logy: bool = False
    facet: bool = False  # split into one small panel per series (always if facet, or when several runs and >4 series)


@dataclass
class Group:
    filename: str
    title: str
    panels: list


def per_type(key):
    return [Series(t, (f"{TL}/{t}/{key}",), kind=t) for t in TERRAIN_TYPES]


def tags_matching(runs, pattern):
    rx = re.compile(pattern)
    return sorted({t for r in runs for t in r.scalars if rx.fullmatch(t)})


def reward_terms(runs):
    """Split Episode_Reward/* into positive and penalty terms (known weights; unknown terms by the sign of their data)."""
    pos, neg = [], []
    for tag in tags_matching(runs, r"Episode_Reward/.+"):
        name = tag.split("/", 1)[1]
        if name in EXCLUDED_TERMS:
            continue
        if name in POSITIVE_TERMS:
            pos.append(tag)
            continue
        means = [np.nanmean(r.scalars[tag][1]) for r in runs if tag in r.scalars]
        (pos if np.nanmean(means) > 0 else neg).append(tag)
    # order penalties by typical magnitude (largest first) so the legend reads top-down
    neg.sort(key=lambda t: -np.nanmean([np.nanmean(np.abs(r.scalars[t][1])) for r in runs if t in r.scalars]))
    return pos, neg


def short(tag):
    return tag.split("/")[-1]


def build_groups(runs):
    pos, neg = reward_terms(runs)
    term = lambda tags: [Series(short(t), (t,)) for t in tags]  # noqa: E731
    overall = Series("overall mean", (f"{TL}/mean", TL), kind="overall")  # v1 name, then v0 name
    groups = [
        Group("01_curriculum.png", "Curriculum", [
            Panel("Terrain level mean", "terrain level (row)", per_type("level_mean") + [overall]),
            Panel("Terrain level max", "terrain level (row)", per_type("level_max")),
            Panel("Velocity command curriculum", "lin_vel_cmd_levels", [Series("lin_vel_cmd_levels", ("Curriculum/lin_vel_cmd_levels",))]),
        ]),
        Group("02_promotion.png", "Curriculum promotion / demotion", [
            Panel("Fraction promoted", "fraction of finished episodes", per_type("frac_promoted")),
            Panel("Fraction demoted", "fraction of finished episodes", per_type("frac_demoted")),
        ]),
        Group("03_safety.png", "Safety (mean per finished episode)", [
            Panel("Fell", "fraction of episodes", per_type("ep_fell")),
            Panel("Undesired contact steps", "steps / episode", per_type("ep_contact_steps")),
            Panel("Joint position limit steps", "steps / episode", per_type("ep_joint_pos_limit_steps")),
            Panel("Joint velocity limit steps", "steps / episode", per_type("ep_joint_vel_limit_steps")),
            Panel("Distance walked", "m / episode", per_type("ep_distance")),
        ]),
        Group("04_survival.png", "Survival", [
            Panel("Termination causes", "fraction of resets", term(tags_matching(runs, r"Episode_Termination/.+"))),
            Panel("Mean episode length", "steps", [Series("mean_episode_length", ("Train/mean_episode_length",))]),
        ]),
        Group("05_tracking.png", "Velocity tracking", [
            Panel("track_lin_vel_xy reward", "reward / episode", [Series("track_lin_vel_xy", ("Episode_Reward/track_lin_vel_xy",))]),
            Panel("track_ang_vel_z reward", "reward / episode", [Series("track_ang_vel_z", ("Episode_Reward/track_ang_vel_z",))]),
            Panel("Tracking error", "error", term(tags_matching(runs, r"Metrics/base_velocity/.+"))),
        ]),
        Group("06_rewards_positive.png", "Rewards: positive terms", [
            Panel("Positive reward terms", "reward / episode", term(pos)),
            Panel("Total mean reward", "reward", [Series("mean_reward", ("Train/mean_reward",))]),
        ]),
        Group("07_rewards_penalty.png", "Rewards: penalty terms (one chart)", [
            Panel("Penalty reward terms", "reward / episode", term(neg)),
        ]),
        Group("08_rewards_penalty_terms.png", "Rewards: penalty terms (own y-scale each)", [
            Panel("", "reward / episode", term(neg), facet=True),
        ]),
        Group("09_ppo.png", "PPO health", [
            Panel("Surrogate loss", "loss", [Series("surrogate", ("Loss/surrogate",))]),
            Panel("Value function loss", "loss", [Series("value_function", ("Loss/value_function",))], logy=True),
            Panel("Entropy", "entropy", [Series("entropy", ("Loss/entropy",))]),
            Panel("Mean action noise std", "std", [Series("mean_noise_std", ("Policy/mean_noise_std",))]),
            Panel("Learning rate", "learning rate", [Series("learning_rate", ("Loss/learning_rate",))], logy=True),
        ]),
    ]
    if len(runs) > 1:  # one overview chart of ~13 penalties x N runs is unreadable; the per-term grid covers it
        groups = [g for g in groups if g.filename != "07_rewards_penalty.png"]
    return groups


def expand_facets(panels, n_runs):
    out = []
    for p in panels:
        if p.facet or (n_runs > 1 and len(p.series) > 4):
            prefix = f"{p.title}: " if p.title else ""
            out += [Panel(prefix + s.label, p.ylabel, [s], p.logy) for s in p.series]
        else:
            out.append(p)
    return out


# --------------------------------------------------------------------------------------------------------------- plot
def series_look(series_idx, s, run_idx, n_runs, n_series):
    """(color, linestyle). One run: color = series. Several runs: color = run, style = series."""
    if n_runs == 1:
        if s.kind in TYPE_COLOR:
            return TYPE_COLOR[s.kind], "-"
        return PALETTE[series_idx % len(PALETTE)], STYLES[(series_idx // len(PALETTE)) % len(STYLES)]
    style = TYPE_STYLE.get(s.kind, STYLES[series_idx % len(STYLES)]) if n_series > 1 else "-"
    return PALETTE[run_idx % len(PALETTE)], style


def style_axes(ax, title, ylabel, logy):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("iteration", fontsize=8, color=INK2)
    ax.set_ylabel(ylabel, fontsize=8, color=INK2)
    ax.tick_params(labelsize=7, colors=INK2)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbcb7")
    if logy:
        ax.set_yscale("log")


def plot_group(group, runs, args, missing):
    n_runs = len(runs)
    panels = expand_facets(group.panels, n_runs)
    drawable = []
    for p in panels:
        found = []
        for si, s in enumerate(p.series):
            for ri, r in enumerate(runs):
                tag = next((t for t in s.tags if t in r.scalars), None)
                if tag is None:
                    missing.setdefault(r.label, set()).add(s.tags[0])
                elif len(r.scalars[tag][0]):
                    found.append((si, s, ri, r, tag))
        if found:
            drawable.append((p, found))
    if not drawable:
        return None

    ncols = min(3, len(drawable)) if len(drawable) != 4 else 2
    nrows = math.ceil(len(drawable) / ncols)
    width = max(5.4 * ncols, 11.0)  # a single wide panel still fits the title and an outside legend
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 3.7 * nrows + 0.7), squeeze=False, layout="constrained")
    fig.patch.set_facecolor("white")
    for ax in axes.flat[len(drawable):]:
        ax.set_visible(False)

    for ax, (p, found) in zip(axes.flat, drawable):
        logy = p.logy and all(np.all(r.scalars[tag][1] > 0) for _, _, _, r, tag in found)
        style_axes(ax, p.title, p.ylabel, logy)
        for si, s, ri, r, tag in found:
            steps, vals = r.scalars[tag]
            color, ls = series_look(si, s, ri, n_runs, len(p.series))
            if not args.no_raw and args.smooth > 1:
                ax.plot(steps, vals, color=color, linestyle=ls, linewidth=0.7, alpha=0.18)
            ax.plot(steps, smooth(vals, args.smooth), color=color, linestyle=ls, linewidth=1.8,
                    label=s.label if n_runs == 1 else None)
        if n_runs == 1 and len(p.series) > 1:
            if len(found) > 6:  # long legend goes outside the axes so it never covers the curves
                ax.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.01, 1.0))
            else:
                ax.legend(fontsize=7, frameon=False, labelcolor=INK)
        elif n_runs > 1 and len(p.series) > 1:  # line-style key; the run colors are in the figure legend
            present = sorted({si for si, *_ in found})
            handles = [Line2D([], [], color=INK2, linewidth=1.6,
                              linestyle=series_look(si, p.series[si], 0, n_runs, len(p.series))[1],
                              label=p.series[si].label) for si in present]
            ax.legend(handles=handles, fontsize=7, frameon=False, labelcolor=INK)

    title = group.title + ("" if n_runs > 1 else f"  —  {runs[0].label}")
    if args.smooth > 1:
        title += f"   (moving average over {args.smooth} points" + ("" if args.no_raw else "; faint = raw") + ")"
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    if n_runs > 1:
        handles = [Line2D([], [], color=PALETTE[i % len(PALETTE)], linewidth=2.4, label=f"{r.label} (to it {r.last_iter})")
                   for i, r in enumerate(runs)]
        fig.legend(handles=handles, loc="outside upper right", ncol=min(n_runs, 4), fontsize=8, frameon=False, labelcolor=INK)

    out = args.out / group.filename
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Static PNG plots of SafeLoco training runs (read-only, CPU only).")
    parser.add_argument("runs", nargs="+", type=Path, help="Run folders (each holds events.out.tfevents.*).")
    parser.add_argument("--labels", nargs="+", default=None, help="One label per run, e.g. Baseline RewardPenalty HardGate (default: folder name).")
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: plots/<timestamp>/).")
    parser.add_argument("--smooth", type=int, default=10, help="Moving-average window in logged points (1 = off). Default 10.")
    parser.add_argument("--no-raw", action="store_true", help="Do not draw the faint unsmoothed curve behind each line.")
    parser.add_argument("--dpi", type=int, default=140)
    args = parser.parse_args()

    if args.labels is not None and len(args.labels) != len(args.runs):
        parser.error(f"--labels has {len(args.labels)} entries but {len(args.runs)} runs were given")
    if len(args.runs) > len(PALETTE):
        parser.error(f"at most {len(PALETTE)} runs per plot (one color each)")
    labels = args.labels or [p.name for p in args.runs]
    args.out = args.out or REPO_ROOT / "plots" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    for run_dir in args.runs:  # never write into a run folder
        if args.out.resolve() == run_dir.resolve() or run_dir.resolve() in args.out.resolve().parents:
            parser.error("--out must not be inside a run folder")

    runs = []
    for path, label in zip(args.runs, labels):
        print(f"Reading {path} ...", flush=True)
        run = load_run(path, label)
        print(f"  {label}: {len(run.scalars)} scalar tags, last iteration {run.last_iter}")
        runs.append(run)

    args.out.mkdir(parents=True, exist_ok=True)
    missing, written = {}, []
    for group in build_groups(runs):
        out = plot_group(group, runs, args, missing)
        if out is None:
            print(f"  skipped {group.filename}: none of the runs logged these tags")
        else:
            written.append(out)

    with open(args.out / "runs.txt", "w", encoding="utf-8") as f:
        f.write(f"generated {datetime.now():%Y-%m-%d %H:%M:%S}, smooth={args.smooth}\n")
        for r in runs:
            f.write(f"{r.label}\t{r.path}\tlast iteration {r.last_iter}\n")

    if missing:
        print("\nNote: tags not logged by some runs were skipped (normal for Baseline-v0 / older runs):")
        for label, tags in missing.items():
            print(f"  {label}: {len(tags)} tags, e.g. " + ", ".join(sorted(tags)[:4]) + (" ..." if len(tags) > 4 else ""))
    print(f"\nWrote {len(written)} PNGs to {args.out}:")
    for p in written:
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
