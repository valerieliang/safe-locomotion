"""Append one training run to runs/runs.csv.

Reads the run folder that rsl_rl / Isaac Lab writes (params/agent.yaml, params/env.yaml,
TensorBoard event files) and records what we need to reproduce and compare runs.

Usage (from the safe-locomotion repo root, with the Isaac Lab venv active):
    python scripts/log_run.py --variant Baseline --latest logs/rsl_rl/safeloco_g1_b0_v0
    python scripts/log_run.py --variant Baseline --run_dir logs/rsl_rl/safeloco_g1_b0_v0/<run folder>
Optional: --notes "..."  --storage "<drive/HF link>"  --dry_run
"""

import argparse
import csv
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

CSV_PATH = Path(__file__).resolve().parent.parent / "runs" / "runs.csv"
COLUMNS = [
    "logged_at", "variant", "train_seed", "run_dir", "run_path", "task_code_commit", "task_code_dirty",
    "safe_loco_commit", "num_envs", "max_iterations", "iterations_logged", "wall_time_h",
    "final_terrain_level", "max_terrain_level", "final_stairs_level", "max_stairs_level",
    "final_ramp_level", "max_ramp_level", "final_mean_episode_length", "storage", "notes",
]
# Overall terrain level: v1 runs log ".../mean", v0 runs log the bare tag. First one found wins.
TERRAIN_TAGS = ["Curriculum/terrain_levels/mean", "Curriculum/terrain_levels"]
# Per-terrain-type levels (v1 only); columns stay empty for v0 runs.
TERRAIN_TYPE_TAGS = {
    "stairs": "Curriculum/terrain_levels/stairs/level_mean",
    "ramp": "Curriculum/terrain_levels/ramp/level_mean",
}
EP_LEN_TAGS = ["Train/mean_episode_length", "Episode/mean_episode_length"]


class _TolerantLoader(yaml.SafeLoader):
    """SafeLoader that turns Python-specific tags (e.g. !!python/tuple) into plain data."""


def _construct_any(loader, tag_suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_TolerantLoader.add_multi_constructor("tag:yaml.org,2002:python/", _construct_any)
_TolerantLoader.add_multi_constructor("!", _construct_any)


def load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_TolerantLoader) or {}


def read_simple_yaml(path: Path) -> dict:
    """Parse flat 'key: value' lines as strings (YAML would turn a hash like 0123456 into an int, 'yes' into True)."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip().strip("\"'")
    return out


def git(args, cwd: Path) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def read_scalars(run_dir: Path) -> dict:
    """Return {tag: [(step, value, wall_time), ...]} from TensorBoard event files, or {} if unavailable."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("[warn] tensorboard not installed; skipping curve stats (pip install tensorboard)")
        return {}
    out = {}
    for ev_file in sorted(run_dir.glob("events.out.tfevents.*")):
        acc = EventAccumulator(str(ev_file), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            out.setdefault(tag, []).extend((e.step, e.value, e.wall_time) for e in acc.Scalars(tag))
    for tag in out:
        out[tag].sort()
    return out


def summarize(run_dir: Path) -> dict:
    agent = load_yaml(run_dir / "params" / "agent.yaml")
    env = load_yaml(run_dir / "params" / "env.yaml")
    scalars = read_scalars(run_dir)

    row = {
        "train_seed": agent.get("seed", env.get("seed", "")),
        "max_iterations": agent.get("max_iterations", ""),
        "num_envs": (env.get("scene") or {}).get("num_envs", ""),
    }

    all_points = [p for pts in scalars.values() for p in pts]
    if all_points:
        walls = [p[2] for p in all_points]
        row["wall_time_h"] = round((max(walls) - min(walls)) / 3600, 2)
        # rsl_rl also logs some curves (e.g. Train/mean_reward/time) against elapsed seconds,
        # so only count steps from per-iteration tags.
        iter_steps = [p[0] for tag, pts in scalars.items() if not tag.endswith("/time") for p in pts]
        if iter_steps:
            row["iterations_logged"] = max(iter_steps)
    terrain_tag = next((t for t in TERRAIN_TAGS if t in scalars), None)
    if terrain_tag:
        vals = [p[1] for p in scalars[terrain_tag]]
        row["final_terrain_level"] = round(vals[-1], 3)
        row["max_terrain_level"] = round(max(vals), 3)
    else:
        print(f"[warn] none of {TERRAIN_TAGS} found in TensorBoard logs")
    for name, tag in TERRAIN_TYPE_TAGS.items():
        if tag in scalars:
            vals = [p[1] for p in scalars[tag]]
            row[f"final_{name}_level"] = round(vals[-1], 3)
            row[f"max_{name}_level"] = round(max(vals), 3)
    for tag in EP_LEN_TAGS:
        if tag in scalars:
            row["final_mean_episode_length"] = round(scalars[tag][-1][1], 1)
            break

    # Which code was this run trained on? Prefer what train.py recorded at training time.
    git_info = read_simple_yaml(run_dir / "params" / "git.yaml")
    if git_info.get("short") or git_info.get("commit"):
        row["task_code_commit"] = str(git_info.get("short") or str(git_info["commit"])[:7])
        row["task_code_dirty"] = str(git_info.get("dirty", ""))
    elif git(["rev-parse", "--show-toplevel"], run_dir):
        # Older run without params/git.yaml: infer from the folder's start time (YYYY-MM-DD_HH-MM-SS[_name]).
        try:
            start = datetime.strptime(run_dir.name[:19], "%Y-%m-%d_%H-%M-%S")
        except ValueError:
            start = None
        inferred = git(["log", "-1", "--format=%h", f"--before={start:%Y-%m-%d %H:%M:%S}"], run_dir) if start else ""
        if inferred:
            row["task_code_commit"] = inferred
            row["task_code_dirty"] = "unknown"
            print(f"[warn] no params/git.yaml in {run_dir.name}; task_code_commit '{inferred}' INFERRED as the last "
                  f"commit before the run started ({start:%Y-%m-%d %H:%M:%S}); dirty state unknown")
        else:
            print(f"[warn] no params/git.yaml in {run_dir.name} and could not infer a commit from the folder name")
    return row


def migrate_csv_header():
    """If runs.csv was written with an older column set, rewrite it with COLUMNS (new columns left empty)."""
    if not CSV_PATH.exists():
        return
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames == COLUMNS:
            return
        old_cols = reader.fieldnames or []
        rows = list(reader)
    dropped = [c for c in old_cols if c not in COLUMNS]
    if dropped:
        raise SystemExit(f"{CSV_PATH} has columns not in COLUMNS ({dropped}); refusing to rewrite it")
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    print(f"Rewrote {CSV_PATH} header to the current columns ({len(rows)} existing rows kept)")


def pick_latest(root: Path) -> Path:
    runs = [d for d in root.iterdir() if d.is_dir() and (d / "params").exists()]
    if not runs:
        raise SystemExit(f"No run folders with params/ found in {root}")
    return max(runs, key=lambda d: d.stat().st_mtime)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_dir", type=Path, help="A single run folder")
    src.add_argument("--latest", type=Path, metavar="EXPERIMENT_DIR", help="Use the newest run in this folder")
    p.add_argument("--variant", required=True, help="Baseline, RewardPenalty, HardGate, SoftScore or Adaptive")
    p.add_argument("--storage", default="", help="Where the full run folder is backed up")
    p.add_argument("--notes", default="")
    p.add_argument("--dry_run", action="store_true", help="Print the row without writing it")
    a = p.parse_args()

    run_dir = (a.run_dir or pick_latest(a.latest)).resolve()
    if not (run_dir / "params").exists():
        raise SystemExit(f"{run_dir} does not look like a run folder (no params/)")

    row = {c: "" for c in COLUMNS}
    row.update(summarize(run_dir))
    row.update({
        "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "variant": a.variant,
        "run_dir": run_dir.name,
        "run_path": str(run_dir),
        "safe_loco_commit": git(["rev-parse", "--short", "HEAD"], CSV_PATH.parent.parent),
        "storage": a.storage,
        "notes": a.notes,
    })

    for k in COLUMNS:
        print(f"  {k:26s} {row[k]}")
    if row.get("task_code_dirty") == "yes":
        print("[warn] task code has uncommitted changes; the commit hash may not match what was trained")
    if a.dry_run:
        return

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    migrate_csv_header()
    new_file = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    print(f"Appended to {CSV_PATH}")


if __name__ == "__main__":
    main()
