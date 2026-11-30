"""Compare the saved configs (params/env.yaml + params/agent.yaml) of two training runs.

Use it to prove two runs were trained under identical settings, e.g. the ported
SafeLoco-G1-Baseline-v0 task vs. the original unitree_rl_lab Baseline run, or two variants that
should differ only in the curriculum.

Module paths are normalized (unitree_rl_lab.tasks.locomotion.mdp -> safe_locomotion.tasks.mdp)
so a pure package rename does not count as a difference.

Usage:
    python scripts/compare_env_yaml.py RUN_DIR_A RUN_DIR_B
    python scripts/compare_env_yaml.py RUN_DIR_A RUN_DIR_B --ignore seed run_name experiment_name
"""

import argparse
from pathlib import Path

import yaml

RENAMES = [
    ("unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg", "safe_locomotion.tasks.g1.velocity_env_cfg"),
    ("unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg", "safe_locomotion.tasks.g1.rsl_rl_ppo_cfg"),
    ("unitree_rl_lab.tasks.locomotion.mdp", "safe_locomotion.tasks.mdp"),
    ("unitree_rl_lab.assets.robots.unitree", "safe_locomotion.assets.unitree"),
]
# Keys that legitimately differ between runs and are ignored by default.
DEFAULT_IGNORE = {"run_name", "experiment_name", "seed", "device", "resume", "load_run", "load_checkpoint", "logger"}


class _Loader(yaml.SafeLoader):
    pass


def _any(loader, suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", _any)
_Loader.add_multi_constructor("!", _any)


def load(path: Path):
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_Loader) or {}


def norm(v):
    if isinstance(v, str):
        for a, b in RENAMES:
            v = v.replace(a, b)
        return v.replace("\\", "/")
    return v


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flatten(v, f"{prefix}{i}."))
    else:
        out[prefix.rstrip(".")] = norm(d)
    return out


def compare(name, a: Path, b: Path, ignore: set) -> int:
    fa, fb = flatten(load(a)), flatten(load(b))
    keys = sorted(set(fa) | set(fb))
    diffs = [k for k in keys if k.split(".")[-1] not in ignore and fa.get(k, "<missing>") != fb.get(k, "<missing>")]
    print(f"\n=== {name}: {len(diffs)} difference(s) ===")
    for k in diffs:
        print(f"  {k}\n      A: {fa.get(k, '<missing>')}\n      B: {fb.get(k, '<missing>')}")
    return len(diffs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_a", type=Path)
    p.add_argument("run_b", type=Path)
    p.add_argument("--ignore", nargs="*", default=None, help=f"Leaf keys to ignore (default: {sorted(DEFAULT_IGNORE)})")
    a = p.parse_args()
    ignore = DEFAULT_IGNORE if a.ignore is None else set(a.ignore)
    n = 0
    for f in ("env.yaml", "agent.yaml"):
        n += compare(f, a.run_a / "params" / f, a.run_b / "params" / f, ignore)
    print("\nRESULT:", "IDENTICAL (apart from ignored keys)" if n == 0 else f"{n} difference(s) found")


if __name__ == "__main__":
    main()
