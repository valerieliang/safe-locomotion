# Results

Explained in [docs/study/results.md](../docs/study/results.md). Rebuild with `scripts/analysis/build_results.py`.

In every figure: **black** = control (distance-only promotion), **colour** = curriculum-only rules,
**dashed or pale grey** = reward-change reference. One training seed per variant.

| Folder | Contents |
|---|---|
| `figures/summary/` | `curriculum_limits.png` (start here), `safety_vs_capability.png` |
| `figures/by_terrain_row/` | final checkpoint: joint limits, contacts, falls, distance per terrain row |
| `figures/training/` | curves over training, and how often each rule refused a promotion |
| `data/sweeps/` | `row_sweep.py` output per run |
| `data/curves/` | training curves, one row per iteration |
| `data/tables/` | summary tables |
| `data/runs.txt` | which runs are included |
