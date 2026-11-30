"""Write a TensorBoard "Custom Scalars" dashboard (multi-line charts) for every SafeLoco run.

The layout is written to its OWN folder, logs/rsl_rl/_layout/, never into a training run. TensorBoard merges custom-scalar
layouts across all runs under --logdir, and each chart's regexes are matched against every run, so one layout covers all
runs and variants (Baseline-v0, Baseline-v1, RewardPenalty, HardGate, ...). Old v0 runs simply show fewer lines (no per-terrain-type tags).

CPU only, no simulator, no torch. Re-running replaces the previous layout (only files inside _layout/ are touched).

Usage (from the repo root):
    python scripts/tb_layout.py                       # writes logs/rsl_rl/_layout/
    tensorboard --logdir logs/rsl_rl                  # then open the CUSTOM SCALARS tab
"""

import argparse
import time
from pathlib import Path

from tensorboard.compat.proto import event_pb2, summary_pb2, tensor_pb2, tensor_shape_pb2, types_pb2
from tensorboard.plugins.custom_scalar import layout_pb2
from tensorboard.plugins.custom_scalar import metadata as cs_metadata
from tensorboard.summary.writer.event_file_writer import EventFileWriter

REPO_ROOT = Path(__file__).resolve().parent.parent

# Shared with scripts/plot_runs.py so both tools group the same tags the same way.
TERRAIN_TYPES = ("flat", "stairs", "ramp")
TL = "Curriculum/terrain_levels"  # prefix of the per-type curriculum tags (Baseline-v1+); Baseline-v0 logs TL itself as one scalar
# Reward terms with positive weight (velocity_env_cfg.py RewardsCfg). Every other Episode_Reward/* term is a penalty.
POSITIVE_TERMS = ("track_lin_vel_xy", "track_ang_vel_z", "alive", "gait", "feet_clearance")
# Logged under Episode_Reward/ but not rewards: safety_counters is a logging hook that always returns 0.
EXCLUDED_TERMS = ("safety_counters",)
SAFETY_KEYS = ("ep_fell", "ep_contact_steps", "ep_joint_pos_limit_steps", "ep_joint_vel_limit_steps", "ep_distance")

_TYPES_RE = "[^/]+"  # any terrain type, so future types appear automatically


def _alt(names):
    return "(" + "|".join(names) + ")"


def build_layout():
    """Return {category title: [(chart title, [regex, ...]), ...]} in display order."""
    per_type = lambda key: rf"{TL}/{_TYPES_RE}/{key}$"  # noqa: E731
    return {
        "1. Curriculum": [
            ("terrain level mean (per type + overall)", [per_type("level_mean"), rf"{TL}(/mean)?$"]),
            ("terrain level max (per type)", [per_type("level_max")]),
            ("lin_vel_cmd_levels", [r"Curriculum/lin_vel_cmd_levels$"]),
        ],
        "2. Promotion": [
            ("frac_promoted (per type)", [per_type("frac_promoted")]),
            ("frac_demoted (per type)", [per_type("frac_demoted")]),
        ],
        "3. Safety (per finished episode, per type)": [(key, [per_type(key)]) for key in SAFETY_KEYS],
        "4. Survival": [
            ("Episode_Termination/*", [r"Episode_Termination/.*"]),
            ("mean_episode_length", [r"Train/mean_episode_length$"]),
        ],
        "5. Tracking": [
            ("track_lin_vel_xy (reward)", [r"Episode_Reward/track_lin_vel_xy$"]),
            ("track_ang_vel_z (reward)", [r"Episode_Reward/track_ang_vel_z$"]),
            ("velocity tracking error (Metrics/base_velocity/*)", [r"Metrics/base_velocity/.*"]),
        ],
        "6. Rewards": [
            ("positive terms", [rf"Episode_Reward/{_alt(POSITIVE_TERMS)}$"]),
            ("penalty terms", [rf"Episode_Reward/(?!{_alt(POSITIVE_TERMS + EXCLUDED_TERMS)}$).*"]),
            ("mean_reward (total)", [r"Train/mean_reward$"]),
        ],
        "7. PPO health": [
            ("Loss/surrogate", [r"Loss/surrogate$"]),
            ("Loss/value_function", [r"Loss/value_function$"]),
            ("Loss/entropy", [r"Loss/entropy$"]),
            ("mean noise std", [r"Policy/mean_noise_std$"]),
            ("learning rate", [r"Loss/learning_rate$"]),
        ],
    }


def to_proto(layout_dict):
    categories = []
    for cat_title, charts in layout_dict.items():
        cat = layout_pb2.Category(title=cat_title)
        for chart_title, regexes in charts:
            cat.chart.add(title=chart_title, multiline=layout_pb2.MultilineChartContent(tag=regexes))
        categories.append(cat)
    return layout_pb2.Layout(category=categories)


def layout_summary(layout_proto):
    """Same Summary as tensorboard.plugins.custom_scalar.summary.pb(), built without TensorFlow."""
    tensor = tensor_pb2.TensorProto(
        dtype=types_pb2.DT_STRING,
        tensor_shape=tensor_shape_pb2.TensorShapeProto(),  # scalar string
        string_val=[layout_proto.SerializeToString()],
    )
    summary = summary_pb2.Summary()
    summary.value.add(tag=cs_metadata.CONFIG_SUMMARY_TAG, metadata=cs_metadata.create_summary_metadata(), tensor=tensor)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--logdir", default=str(REPO_ROOT / "logs" / "rsl_rl"), help="TensorBoard --logdir root.")
    parser.add_argument("--name", default="_layout", help="Sub-folder for the layout (must not be a training run).")
    args = parser.parse_args()

    out = Path(args.logdir) / args.name
    if any(out.glob("model_*.pt")) or (out / "params").exists():
        raise SystemExit(f"Refusing to write: {out} looks like a training run folder.")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("events.out.tfevents.*"):  # replace the previous layout; only our own folder is touched
        old.unlink()

    layout = build_layout()
    writer = EventFileWriter(str(out))
    writer.add_event(event_pb2.Event(wall_time=time.time(), step=0, summary=layout_summary(to_proto(layout))))
    writer.close()

    n_charts = sum(len(c) for c in layout.values())
    print(f"Wrote custom-scalars layout ({len(layout)} categories, {n_charts} charts) to {out}")
    for cat, charts in layout.items():
        print(f"  {cat}")
        for title, regexes in charts:
            print(f"    - {title}:  {'  |  '.join(regexes)}")
    print(f"\nView:  tensorboard --logdir {Path(args.logdir)}   ->  CUSTOM SCALARS tab")


if __name__ == "__main__":
    main()
