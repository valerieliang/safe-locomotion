# 06. Experiment log

History of every run, including the failed ones: most current settings exist because a run failed
without them. Numbers come from `runs/runs.csv`, each run's `params/` and its TensorBoard logs unless
marked otherwise.

## Setup problems (one-time)

| Problem | Fix |
|---|---|
| WSL2 cannot render Isaac Sim | Run natively on Windows |
| NVIDIA driver 595.xx and newer crash the Isaac Sim 5.1 renderer on RTX 50-series | Driver **580.88** |
| Isaac Lab install fails on `flatdict` | `setuptools<80`, then `flatdict==4.0.1 --no-build-isolation`, before installing Isaac Lab |
| Version conflicts | `tensordict==0.8.*`, `h5py==3.11.0` |
| G1 model not found | Clone the G1/29dof part of `unitreerobotics/unitree_model` and set `UNITREE_MODEL_DIR` (see docs/reference/setup.md) |

## v0 runs (blind policy, seed 0, Unitree task plus stairs and ramps)

All on 4096 robots, 10,000-iteration budget, same terrain grid as today (flat / stairs / ramp,
everyone starting on row 0).

### Run 1, Nov 7 23:46: Unitree defaults

- Config: Unitree's command ranges (vx, vy +-0.1, yaw +-0.1) with the speed curriculum on, no falling
  penalty, no action clipping, plain (scalar) noise std.
- Result: the speed curriculum never got past +-0.1 m/s. At 0.1 m/s for 20 s a robot covers at most 2 m,
  so the 4 m promotion was impossible: terrain level stayed at 0. Training diverged at iteration 4593.
- Change: `clip_actions = 10` and `noise_std_type = "log"` (std can no longer go negative or explode).

### Run 2, Nov 8 13:13: stopped immediately

- No log folder survives; this entry is from memory.
- Lesson: `ranges` is what is sampled; `limit_ranges` is only the ceiling for the curriculum. Setting
  `limit_ranges` alone changes nothing.

### Run 3, Nov 8 13:20: full speeds, no falling penalty

- Config: `ranges` = full limits from the start (vx -0.5..1.0, vy +-0.3, yaw +-0.2), speed curriculum
  off, no termination penalty. This is the setup in `patches/unitree_b0_terrain.patch`.
- Result: robots fell after about 4.7 s on average and plateaued; terrain level 0. Stopped at ~5.9k.
- Change: falling must cost something: `termination_penalty`, weight -200.

### (Port check, Nov 8 15:55 and 17:34)

Two short runs in `logs/rsl_rl/safeloco_g1_b0_v0/` (last checkpoints `model_4.pt` and `model_700.pt`) on the run-3 settings, after
porting the task into this repo. Not in `runs.csv`. Probably the port/smoke checks (estimate from the
configs and timing).

### Run 4, Nov 8 18:06: full speeds and falling penalty

- Config: run 3 + `termination_penalty -200` (confirmed in its `params/env.yaml`).
- Result: the robots learned to stand or march in place: 100% survival, no velocity tracking. Stopped at
  ~4k.
- Change: learn slowly first: re-enable the speed curriculum (start at +-0.1, grow to the limits).

### Height bug (found in review before run 5)

The fall check, `base_height` reward and foot clearance used **world z**. On pit terrain the robot
spawns below z = 0, so a robot standing normally at the bottom of a deep pit was already "below 0.2 m".
From the geometry in [environment](../reference/environment.md): stairs pits deeper than about 0.58 m (step height above
~8.3 cm, i.e. rows 3+) and ramp pits from about 14.5 deg (rows 4+) were "fallen" at spawn (estimate).
Fix: measure heights relative to the terrain under the robot (`tasks/mdp/terrain_relative.py`).

### Run 5 = Baseline-v0 seed 0, Nov 8 21:36 (commit d964f32, inferred)

- Config: speed curriculum on (vx, vy start +-0.1, yaw +-0.2), falling penalty, terrain-relative
  heights, clip 10, log std. 10k iterations, 7.95 h.
- Result: first working baseline.
  - Speed command reached 1.0 m/s at iteration ~6,100.
  - Overall terrain level 2.63 at 10k, still rising.
  - About 2-3% of episodes ended in a fall at the end.
  - Blind policy (no height scan).
- Status: **pilot run**, not part of the final results (environment changed in v1).

## Infrastructure changes after run 5

- Repo ported from a fork of unitree_rl_lab into `safe-locomotion`, now at `valerieliang/safe-locomotion`.
- Cleanup PR: runs record their commit in `params/git.yaml` (and `params/git.diff`).
- Final-env PR: the v1 environment (`SafeLoco-G1-Baseline-v1`).
- Later: `tb_layout.py`, `plot_runs.py`, terrain-level columns in `runs.csv`.

## Why v1

1. The paper's policy is **perceptive** (it sees a terrain height scan); ours was blind.
2. Blind Baseline reached only about row 2.6 overall: roughly 7-8 cm stairs and 10-11 deg ramps (estimate,
   from the overall mean, which also includes flat robots). That is far below the eval range (up to 21 cm
   and 30 deg).
3. HardGate needs per-type and safety logging (and a way for the curriculum to read safety counters).
4. 10k iterations looked short (the level was still rising).
5. Robots did not really start on row 0 (initial-reset promotion, see [environment](../reference/environment.md)).

## Baseline-v1 seed 0, Nov 9 20:12 (commit 94e8ba3, clean)

Run folder `2026-11-09_20-12-13_b0v1_seed0`, 15,000 iterations, 12.55 h.

| When | What happened |
|---|---|
| ~4,300 | Speed command reached 1.0 m/s |
| ~4,500 | Stairs and ramp robots start climbing |
| 15,000 | Still rising on stairs and ramps |

Values near the end of training (iterations ~14,600-15,000, read from the logs):

| | flat | stairs | ramp |
|---|---|---|---|
| `level_mean` (final) | 5.5 (plateau since ~6k; flat cycles rows) | **4.78** (still rising) | **4.62** (still rising) |
| `level_max` | 9 | 9 | 8-9 |
| `ep_fell` | ~0.3% | ~1.5-2.5% (about 4% around 8k) | ~0.6% |
| `ep_joint_pos_limit_steps` | ~6-10 | ~42-45 (peak ~59 at 6k) | ~55 |
| `ep_contact_steps` | ~0.7 | ~1.6-1.8 | ~0.8 |
| `ep_joint_vel_limit_steps` | ~0 | ~0.05 | ~0.01 |
| `ep_distance` (m) | ~5.8 | ~4.4 | ~4.5 |

- Overall `Curriculum/terrain_levels/mean` 4.86 at the end. Time-outs ~99.5%.
- Visually it climbs stairs cleanly at row 7 (`play.py --terrain_type stairs --terrain_row 7`).
- A mean row of ~4.7 corresponds to roughly 11-12 cm steps and ~16-17 deg ramps (estimate; row 4 tiles
  are 10.2-12.0 cm and 14.6-17.4 deg).
- Contact and joint-limit counts jumped when robots started climbing (~4.5k). On stairs the joint-limit
  count peaked around 6k and has since come down, while the level kept rising.
- `row_sweep.py` results: see [results.md](../study/results.md).

## Takeaway so far

- Under distance-only promotion, safety violations rose when robots moved onto harder terrain (stairs
  and ramp counts went up 2-3x once climbing began, and stairs and ramps are much worse than flat). This
  is the project's motivation.
- But the perceptive Baseline with Unitree's penalties is already fairly safe: falls are rare and
  undesired-contact steps are about 2 per 1000-step episode on stairs. HardGate has to beat a strong baseline
  ([rewards](../reference/rewards.md), last section).

## Next runs

| Run | Status |
|---|---|
| RewardPenalty, HardGate, SoftScore, Adaptive seed 0 | Done (Nov 28-30); runs, wall times and results in [results.md](../study/results.md) |
| Any variant, seeds 1, 2 | Not run (single seed is a stated limitation) |
| Held-out eval of all final checkpoints | Not run; `row_sweep.py` on training terrain was used as a proxy |
