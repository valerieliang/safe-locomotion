# 05. Logging and tools

## Run folder layout

`logs/rsl_rl/<task as folder name>/<YYYY-MM-DD_HH-MM-SS>_<run_name>/`, e.g.
`logs/rsl_rl/safeloco_g1_b0_v1/2026-11-09_20-12-13_b0v1_seed0/`.

| Item | What it is |
|---|---|
| `model_<iter>.pt` | Checkpoint (actor, critic, optimizer, iteration). Every 100 iterations plus the final one (`model_14999.pt` for a 15k run) |
| `curriculum_<iter>.pt` | (v1) Saved next to every model: each robot's terrain row and column, the command ranges, the step counter. Restored by `--resume` |
| `events.out.tfevents.*` | TensorBoard log |
| `params/env.yaml`, `params/agent.yaml` | Full environment and PPO config as actually used |
| `params/velocity_env_cfg.py` | Copy of the env config source file |
| `params/git.yaml` | Commit, short hash, branch, dirty yes/no at launch (runs after the cleanup PR only) |
| `params/git.diff` | Uncommitted changes at launch |
| `git/safe-locomotion.diff` | git status + diff, written by rsl_rl itself |
| `exported/` | `policy.pt` (TorchScript) and `policy.onnx`, written by `play.py` |
| `videos/` | Videos from `train.py --video` or `play.py --video` |

`logs/`, `outputs/`, checkpoints and event files are **gitignored**. Back up each finished run folder
(drive or Hugging Face) and record the link with `log_run.py --storage "<link>"`.

## TensorBoard tags

| Group | Tags | Notes |
|---|---|---|
| `Curriculum/` | `lin_vel_cmd_levels`, `terrain_levels/...` | see below |
| `Episode_Reward/` | one per reward term | see [03_rewards.md](03_rewards.md) |
| `Episode_Termination/` | `time_out`, `base_height`, `bad_orientation` | fraction of finished episodes by cause |
| `Metrics/base_velocity/` | `error_vel_xy`, `error_vel_yaw` | tracking error (lower is better) |
| `Train/` | `mean_reward`, `mean_episode_length` | (also `/time` copies against wall-clock) |
| `Loss/` | `surrogate`, `value_function`, `entropy`, `learning_rate` | PPO health |
| `Policy/` | `mean_noise_std` | exploration noise, should slowly fall |
| `Perf/` | `total_fps`, `collection time`, `learning_time` | speed |

### The 29 new v1 tags

`Curriculum/terrain_levels/<type>/<measurement>` for `<type>` in `flat`, `stairs`, `ramp` (27 tags),
plus `Curriculum/terrain_levels/mean` and `Episode_Reward/safety_counters`. v0 logged a single
`Curriculum/terrain_levels` instead.

| Measurement | Definition (from `curriculums.py` and `safety_counters.py`) | Good direction |
|---|---|---|
| `level_mean` | Mean row of all robots of this type right now | up |
| `level_max` | Highest row of any robot of this type right now | up |
| `frac_promoted` | Among robots of this type resetting now: fraction moved up a row | up (vs demoted) |
| `frac_demoted` | Same, fraction moved down | down |
| `ep_fell` | Fraction of finished episodes that ended by `base_height` or `bad_orientation` | down |
| `ep_distance` | Mean horizontal distance (m) from the spawn point at episode end | up |
| `ep_joint_pos_limit_steps` | Mean steps per episode with **any** joint outside its **soft** position limits (90% of range; same limits as `dof_pos_limits`) | down |
| `ep_joint_vel_limit_steps` | Mean steps per episode with any joint faster than its velocity limit (the actuator limits in `assets/unitree.py`) | down |
| `ep_contact_steps` | Mean steps per episode with > 1 N contact on any body whose name has no "ankle" (same rule as `undesired_contacts`) | down |
| `mean` (no type) | Mean row over all robots | up |
| `Episode_Reward/safety_counters` | Always 0 (logging hook) | stays 0 |

Details:

- `frac_*` and `ep_*` are only logged on steps where a robot of that type resets, so some printouts
  miss them. Values are means over the robots resetting at each step, averaged over the iteration.
- `ep_distance` is measured from the actual spawn point (tile centre + up to 0.5 m offset).
  Promotion uses distance from the tile centre, so the two can differ by up to about 0.7 m.
- An episode of 1000 steps can have up to 1000 limit or contact steps.
- The spec's `joint_limit_violations` is "position **or** velocity". The counter exists
  (`joint_limit_steps`) and is in `row_sweep.py` output, but it is not logged to TensorBoard.

### What to watch

The **stairs** tags matter most: stairs is the main stress terrain in the eval spec.

Healthy Baseline-v1 run (seed 0, from its logs):

1. `Train/mean_episode_length` goes to about 1000 and `Episode_Termination/time_out` to about 99%.
2. `Curriculum/lin_vel_cmd_levels` climbs from 0.1 to 1.0 (reached at iteration ~4,300).
3. Only then do stairs and ramp robots start climbing: `stairs/level_mean` and `ramp/level_mean` rise
   from about iteration 4,500 and keep rising. `flat/level_mean` levels off near 5.4, because flat robots
   pass the top and get sent to random rows, so their mean just cycles.
4. On stairs and ramps, `frac_promoted` stays a bit above `frac_demoted` (about 0.48 vs 0.44 on stairs at
   the end).
5. `ep_fell` stays low while levels rise.

## Tools

All commands run from the repo root with the venv active.

### `scripts/rsl_rl/train.py`

Train, smoke-test or resume. See [04_training.md](04_training.md). Main options: `--task`, `--seed`,
`--run_name`, `--num_envs`, `--max_iterations`, `--headless`, `--resume --load_run --checkpoint`,
`--video`.

### `scripts/rsl_rl/play.py`

Watch or record a checkpoint, and export `policy.pt` / `policy.onnx` to `exported/`.

```powershell
# free play: 32 robots on a small 2 x 10 grid, random commands
python scripts\rsl_rl\play.py --task SafeLoco-G1-Baseline-v1 --checkpoint <path>\model_14999.pt
# pinned: all robots on stairs row 8, constant 0.5 m/s forward, curriculum off, no pushes, camera follows robot 0
python scripts\rsl_rl\play.py --task SafeLoco-G1-Baseline-v1 --checkpoint <path>\model_14999.pt --num_envs 8 --terrain_type stairs --terrain_row 8
# same, headless video of 500 steps (10 s), faster command
python scripts\rsl_rl\play.py --task SafeLoco-G1-Baseline-v1 --checkpoint <path>\model_14999.pt --headless --video --video_length 500 --num_envs 8 --terrain_type ramp --terrain_row 5 --forward_speed 1.0
```

`--terrain_type` (`flat` / `stairs` / `ramp`), `--terrain_row` (0-9, default 0) and `--forward_speed`
(default 0.5 m/s) need the v1 task. Pinned rows are the same difficulty as training rows. Without
`--checkpoint`, the newest run's latest model is used. `--real-time` slows it to real time.

### `scripts/row_sweep.py`

Quick capability check, **not** the official eval. For each (type, row): pin N robots there, constant
forward command, no pushes, curriculum off, run one 20 s episode each. Prints a table per type and writes
a CSV (default `outputs/row_sweep_<run>_<checkpoint>.csv`).

```powershell
python scripts\row_sweep.py --headless --checkpoint <path>\model_14999.pt
python scripts\row_sweep.py --headless --checkpoint <path>\model_14999.pt --num_robots 50 --types stairs ramp --rows 0 3 6 9 --csv outputs\sweep.csv
```

Columns: `terrain, row, param_lo, param_hi` (step height in m or slope in deg for that row), `n`,
`success_rate` (did not fall), `mean_distance_m`, `mean_path_length_m`, `mean_joint_pos_limit_steps`,
`mean_joint_vel_limit_steps`, `mean_joint_limit_steps`, `mean_contact_steps`, `mean_episode_steps`.
Flat is run once (row 0). Differences from the real eval: training terrain, training friction and mass
randomization still on, training spawn (pit centre, random yaw).

### `scripts/log_run.py`

Appends one finished run to `runs/runs.csv`. Reads `params/` and the event files (CPU only).

```powershell
python scripts\log_run.py --variant Baseline --run_dir logs\rsl_rl\safeloco_g1_baseline_v1\<run folder> --storage "<link>" --notes "..."
python scripts\log_run.py --variant Baseline --latest logs\rsl_rl\safeloco_g1_baseline_v1 --dry_run
```

### `runs/runs.csv` columns

| Column | Meaning |
|---|---|
| `logged_at` | When `log_run.py` ran |
| `variant` | Baseline, RewardPenalty, HardGate, SoftScore, Adaptive |
| `train_seed` | Seed from `agent.yaml` |
| `run_dir`, `run_path` | Run folder name and full local path |
| `task_code_commit`, `task_code_dirty` | Commit the run trained on (from `params/git.yaml`; for older runs inferred from the folder time, dirty = unknown) |
| `safe_loco_commit` | Repo commit when the row was logged |
| `num_envs`, `max_iterations`, `iterations_logged` | Config and how far the run got |
| `wall_time_h` | Hours between first and last logged point |
| `final_terrain_level`, `max_terrain_level` | Last and highest value of the overall mean level |
| `final_stairs_level`, `max_stairs_level`, `final_ramp_level`, `max_ramp_level` | Same for `stairs/level_mean` and `ramp/level_mean` (empty for v0) |
| `final_mean_episode_length` | Last `Train/mean_episode_length` |
| `storage` | Backup link |
| `notes` | Free text (failures, what was learned) |

### `scripts/compare_env_yaml.py`

Proves two runs used the same settings. Compares `params/env.yaml` and `params/agent.yaml` leaf by leaf.
Ignores `run_name`, `experiment_name`, `seed`, `device`, `resume`, `load_run`, `load_checkpoint`,
`logger` by default, and treats the unitree_rl_lab -> safe_locomotion package rename as no difference.

```powershell
python scripts\compare_env_yaml.py <run A> <run B>
python scripts\compare_env_yaml.py <run A> <run B> --ignore seed run_name
```

Use it for every new variant: RewardPenalty vs Baseline should differ only in reward weights, HardGate vs Baseline only in the
`terrain_levels` function.

### `scripts/tb_layout.py`

Writes a TensorBoard **Custom Scalars** dashboard (7 groups, 23 multi-line charts: curriculum,
promotion, safety, survival, tracking, rewards, PPO health) to `logs/rsl_rl/_layout/`. It never writes
into a run folder. One layout matches all runs and variants.

```powershell
python scripts\tb_layout.py
tensorboard --logdir logs\rsl_rl        # open the CUSTOM SCALARS tab
```

### `scripts/plot_runs.py`

Static PNGs of one or more runs for the report, same groups as the dashboard (`01_curriculum.png` to
`09_ppo.png`). One run: one colour per line. Several runs: one colour per run, line style per terrain
type (flat solid, stairs dashed, ramp dotted). Works on runs in progress and on v0 runs (missing tags are
skipped and listed). Output: `plots/<timestamp>/` by default.

```powershell
python scripts\plot_runs.py logs\rsl_rl\safeloco_g1_baseline_v1\<run>
python scripts\plot_runs.py <Baseline run> <RewardPenalty run> <HardGate run> --labels Baseline RewardPenalty HardGate
python scripts\plot_runs.py <run> --smooth 50 --out plots\b0_final
```
