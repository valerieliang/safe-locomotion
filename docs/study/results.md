# Results: how far curriculum-only changes go (G1, Isaac Lab)

Status (2026-11-30): **all five runs complete (seed 0 each).** Every saved config was checked against Baseline with
`scripts/compare_env_yaml.py`: each differs only in its intended settings. Every number below comes from
[`results/data/`](../../results/data/); rebuild with the command in [Reproducing](#7-reproducing).

## 1. Question

If only the promotion rule changes (reward and PPO untouched), how much of the policy's behaviour can that change?
The probe is safety: joint-limit use, non-foot contacts, falls. See [question.md](question.md).

## 2. Setup (shared by every variant)

| | |
|---|---|
| Robot / simulator | Unitree G1 29-dof, Isaac Sim 5.1 + Isaac Lab 2.3, rsl_rl PPO |
| Terrain | 10 difficulty rows x 20 columns, 8 x 8 m tiles; columns split into flat, stairs (step 3-21 cm), ramp (2.9-30 deg) |
| Episode | 20 s, 50 Hz control (physics 200 Hz, decimation 4) = 1000 steps |
| Observations | proprioception with 5-step history + 187-ray height scan (actor 667 dims, critic 682) |
| Commands | speed curriculum from vx, vy +-0.1 m/s up to vx -0.5..1.0, vy +-0.3, yaw +-0.2 rad/s |
| Rewards | Unitree G1 reward set + termination penalty -200 (full list: [rewards.md](../reference/rewards.md)) |
| Policy / critic | MLP 512-256-128, ELU |
| PPO | 4096 envs x 24 steps = 98,304 samples/iter, 5 epochs, 4 mini-batches, lr 1e-3 adaptive (KL 0.01), gamma 0.99, lambda 0.95, clip 0.2, entropy 0.01 |
| Budget | 15,000 iterations (~1.47 B samples) per run, final checkpoint `model_14999.pt` only |
| Seeds | training seed 0 (one seed per variant); seed 1234567 reserved for held-out eval terrain |

Exact settings for each run are in its `params/env.yaml` and `params/agent.yaml`.

## 3. Variants

Baseline is the control. HardGate, SoftScore and Adaptive change only the curriculum. RewardPenalty changes only the
reward and is a reference. Each changes exactly one piece of Baseline.

| Variant | What changes | Settings |
|---|---|---|
| **Baseline** | baseline: promote if walked > half a tile (4 m) | - |
| **RewardPenalty** | larger safety penalties in the reward (promotion = Baseline) | `dof_pos_limits` -5 -> -50, `undesired_contacts` -1 -> -10 (x10) |
| **HardGate** | hard gate: promote iff far AND no fall AND jl <= 5 % AND contact <= 0.5 % of episode steps | `max_joint_limit_frac` 0.05, `max_contact_frac` 0.005 |
| **SoftScore** | soft score: promote iff `0.5*dist + 0.5*safety >= 0.75`, dist = distance / 4 m (clipped to 1), safety = 0 if fell else `1 - clip(0.5*jl/5% + 0.5*con/0.5%)` | thresholds as HardGate, `alpha` 0.5, `promote_score` 0.75 |
| **Adaptive** | HardGate with both thresholds tightening linearly with the robot's level: `thr * (1 - 0.6 * level / 9)`, i.e. 5 % / 0.5 % at row 0 down to 2 % / 0.2 % at row 9 | base thresholds as HardGate, `tighten` 0.6 |

Demotion is identical to Baseline in every variant. jl = fraction of steps with a joint position/velocity limit exceeded;
con = fraction of steps with non-ankle contact > 1 N.

## 4. Runs

| Variant | Run folder(s) | Code commit | Wall time | Notes |
|---|---|---|---|---|
| Baseline | `safeloco_g1_b0_v1/2026-11-09_20-12-13_b0v1_seed0` | 94e8ba3 | 12.6 h | |
| RewardPenalty | `safeloco_g1_b1_v1/2026-11-28_01-48-36_b1_seed0` | 25533a3 (+ uncommitted x10 weights, confirmed in its env.yaml) | 12.3 h | |
| SoftScore | `safeloco_g1_s2_v1/2026-11-28_19-09-14_s2_seed0` + `.../2026-11-29_02-13-22_s2_seed0_resume` | 6b6c4ae | ~5.2 h + 8.4 h | crashed at ~iter 5,300, resumed from `model_5300.pt` with curriculum state restored; curves stitched |
| HardGate | `safeloco_g1_s1_v1/2026-11-28_21-01-39_s1_seed0` | 1bc72e7 (clean) | 16.0 h | trained on a teammate's machine (different GPU, hence longer wall time); only the robot USD path differs in env.yaml (same model file, different location) |
| Adaptive | `safeloco_g1_s3_v1/2026-11-30_01-52-22_s3_seed0` | f41ceca (clean) | 12.6 h | |

Full record: [runs/runs.csv](../../runs/runs.csv). Checkpoints are not in git.

## 5. Results

**Evaluation used here:** `scripts/row_sweep.py` on the final checkpoint: 50 robots per (terrain type, row), one 20 s
episode at a constant 0.5 m/s forward command, training terrain. This is a quick proxy, not the full evaluation in
[`terrain_spec.md`](../reference/terrain_spec.md) (no held-out terrain, no friction grid, no velocity-tracking error, fallen robots are included in the
per-metre rates).

### 5.1 Final checkpoint, averaged over rows 0-9 ([tables/summary_overall.csv](../../results/data/tables/summary_overall.csv))

| Variant | Terrain | Distance (m) | Joint-limit steps / m | Contact steps / m | Fall rate |
|---|---|---|---|---|---|
| Baseline | stairs | 7.44 | 2.51 | 0.195 | 0.000 |
| RewardPenalty | stairs | 5.38 | 0.49 | 0.019 | 0.008 |
| HardGate | stairs | 7.49 | 6.88 | 0.279 | 0.008 |
| SoftScore | stairs | 7.19 | 6.73 | 0.309 | 0.036 |
| Adaptive | stairs | 7.07 | 12.13 | 0.321 | 0.096 |
| Baseline | ramp | 7.51 | 4.82 | 0.010 | 0.006 |
| RewardPenalty | ramp | 6.22 | 0.77 | 0.005 | 0.004 |
| HardGate | ramp | 7.67 | 8.79 | 0.010 | 0.018 |
| SoftScore | ramp | 7.66 | 7.03 | 0.016 | 0.042 |
| Adaptive | ramp | 7.57 | 12.40 | 0.014 | 0.052 |

Per-row values: [tables/summary_by_row.csv](../../results/data/tables/summary_by_row.csv); raw sweeps: [sweeps/](../../results/data/sweeps/).

### 5.2 End of training, mean of the last 100 iterations ([tables/training_final.csv](../../results/data/tables/training_final.csv))

| Variant | Stairs level | Ramp level | Flat level | Joint-limit steps / episode (stairs) | Contact steps / episode (stairs) | Gate: far / refused |
|---|---|---|---|---|---|---|
| Baseline | 4.78 | 4.56 | 5.45 | 39.9 | 1.55 | - |
| RewardPenalty | 2.91 | 3.81 | 5.30 | 7.4 | 0.21 | - |
| HardGate | 3.13 | 4.42 | 5.44 | 45.6 | 1.09 | 0.57 / 0.18 |
| SoftScore | 3.53 | 5.18 | 5.91 | 43.6 | 1.30 | 0.56 / 0.20 |
| Adaptive | 2.45 | 4.17 | 5.47 | 41.6 | 1.11 | 0.59 / 0.22 |

Training-time safety counts are measured at each robot's own terrain level, so variants at different levels are not
directly comparable; the sweep (5.1) compares all variants on the same rows.

### 5.3 Figures ([results/figures/](../../results/figures/))

In every figure the control is solid black, the three curriculum-only rules are solid colour, and the reward
reference is dashed or pale grey.

**Headline: each outcome against the control**

![curriculum limits](../../results/figures/summary/curriculum_limits.png)

![safety vs capability](../../results/figures/summary/safety_vs_capability.png)

**Did the rules actually intervene?**

![gate activity](../../results/figures/training/gate_activity.png)

**Where on the terrain grid the differences are (final checkpoint)**

![joint-limit steps per metre](../../results/figures/by_terrain_row/jl_per_m_vs_level.png)
![distance](../../results/figures/by_terrain_row/distance_vs_level.png)
![fall rate](../../results/figures/by_terrain_row/fall_rate_vs_level.png)
![contact steps per metre](../../results/figures/by_terrain_row/contact_per_m_vs_level.png)

**Over training**

![terrain level](../../results/figures/training/terrain_level.png)
![joint-limit steps](../../results/figures/training/joint_limit_steps.png)

Also in `training/`: contact steps, fall rate, and episode length with tracking reward. The single dip in the
SoftScore curves near iteration 5,300 is the crash and resume.

### 5.4 Observations

- **Curriculum only, HardGate, SoftScore, Adaptive vs Baseline:** all three gated variants walk about as far as Baseline (stairs 7.1-7.5 vs 7.4 m, ramp 7.6-7.7 vs
  7.5 m; further than Baseline on ramp rows 7-9) but use **more** joint-limit steps per metre, not fewer: stairs 6.9 / 6.7 / 12.1
  vs 2.5, ramp 8.8 / 7.0 / 12.4 vs 4.8. Contact steps per metre on stairs are also higher (0.28-0.32 vs 0.20); on ramps
  they are about equal for HardGate (0.010) and slightly higher for the other two.
- **The gap is not uniform across rows.** It is largest on the hardest rows (6-9 on stairs, 8-9 on ramps). HardGate is below
  Baseline in joint-limit steps per metre on stairs rows 1-2 and ramp rows 4-7, and SoftScore is below it on ramp rows 5-7.
  Adaptive is above Baseline on every row of both ([summary_by_row.csv](../../results/data/tables/summary_by_row.csv)).
- **Adaptive, the strictest gate, has the worst safety numbers:** 12.1 joint-limit steps per metre on stairs, fall rate 9.6 %
  on stairs (stairs row 9 survival 44 %, row 8 72 %).
- **Falls:** HardGate 0.8 % (stairs) / 1.8 % (ramp), SoftScore 3.6 % / 4.2 %, Adaptive 9.6 % / 5.2 %, vs Baseline 0 % / 0.6 %. Most are on the
  hardest rows, plus the ramp row 0 effect in section 6.
- **Terrain level reached (stairs):** Baseline 4.8 > SoftScore 3.5 > HardGate 3.1 > RewardPenalty 2.9 > Adaptive 2.5. On ramp, SoftScore (5.2) is above Baseline (4.6).
- **The gates were active in all three:** from ~4k iterations on, 56-59 % of resetting robots were far enough for Baseline's
  rule and 18-22 % were refused by the gate, i.e. roughly a third of would-be promotions blocked (HardGate ~31 %, SoftScore ~36 %,
  Adaptive ~37 %).
- **Velocity tracking and survival during training** were similar for all five (tracking reward 0.83-0.85, episode
  length ~997/1000).
- **Reference, RewardPenalty vs Baseline:** ~5x fewer joint-limit steps per metre on stairs (0.49 vs 2.51) and ~6x on ramps; ~10x fewer contact
  steps on stairs. Distance is lower (stairs 5.4 vs 7.4 m), mostly on stairs rows 6-9 (0.9-3.1 m vs 3.5-7.0 m).
  RewardPenalty reached stairs level 2.9 vs 4.8 by the end of training and started climbing ~1k iterations later.
- **Training-time counts hide the gap.** At each robot's own level, joint-limit steps per episode are similar for the
  control and the three rules (section 5.2). The difference shows when all policies are tested on the same rows (5.1).

## 5.5 What this does and does not show

**Shows, for this robot, terrain and reward:** these three promotion rules intervened often, and none improved safety
averaged over terrain rows. A direct reward change did.

**Does not show:** that no curriculum can improve safety. Untested: other thresholds, rules that also change demotion,
curricula over commands or terrain allocation, a weaker baseline reward with more room to improve, and more seeds.

Possible reasons the lever stopped here (hypotheses, not tested): the rule adds no gradient against joint-limit use;
the baseline reward already penalises joint limits (-5) and contacts (-1); and a 5 % threshold sits near the
control's own average, so the rules trim the tail of behaviour without selecting a different gait.

## 6. Caveats

- **One training seed per variant.** No confidence intervals; differences may include seed-to-seed variation.
- **SoftScore was resumed after a crash** at iteration 5,300 (policy, optimiser and curriculum state restored). The curves are
  continuous across the resume, but it is not an uninterrupted run.
- **Ramp row 0 (the easiest ramp) shows falls for every gated variant and no other:** survival HardGate 92 %, SoftScore 80 %,
  Adaptive 58 %, vs 100 % for Baseline and RewardPenalty and 100 % on ramp rows 1-6 for all variants. It is systematic, not a one-off, and not yet
  explained. Check before presenting it: record a video of Adaptive on that row
  (`play.py --task SafeLoco-G1-Adaptive-v1 --checkpoint <model_14999.pt> --terrain_type ramp --terrain_row 0 --video`)
  and/or rerun `row_sweep.py --types ramp --rows 0`.
- **HardGate was trained on a different machine/GPU.** Same code commit and settings, but simulation results are not
  bit-identical across GPUs.
- The sweep is a proxy (constant 0.5 m/s, training terrain, fallen robots included), not the full held-out evaluation.
- RewardPenalty was logged as "dirty" because its weights were not yet committed; its saved `env.yaml` confirms the weights used.

## 7. Reproducing

```powershell
# from the repo root; does not need Isaac Lab or the GPU
uv run --no-project --with pandas --with scipy --with matplotlib --with tensorboard python scripts/analysis/build_results.py
```

Inputs: [runs.txt](../../results/data/runs.txt) and [sweeps/](../../results/data/sweeps/)`<Variant>_s<seed>.csv`.
Outputs: `results/data/tables/` and `results/figures/`. Training curves are read from the run folders' TensorBoard logs
(written to `results/data/curves/`); where a run folder is not on the machine, the committed curve CSV is used.

**To add a run** (e.g. another seed): copy its run folder to `logs/rsl_rl/<experiment>/` (at least the
`events.out.tfevents.*` file and `params/`), copy its sweep to `results/data/sweeps/<Variant>_s<seed>.csv`, add a line to
`results/data/runs.txt`, rerun the command above, then update sections 4-6. With 2+ seeds per variant the tables and plots get 95 %
confidence intervals automatically.

## 8. Use of AI tools

The figures and tables are generated with `scripts/analysis/build_results.py`, which was written with an AI coding
assistant (Claude Code), as was a first draft of this document (setup, run list, tables and factual observations). The
sweep plots reuse the team's `scripts/analysis/aggregate_sweeps.py`. Per the course policy, acknowledge this in the report.
