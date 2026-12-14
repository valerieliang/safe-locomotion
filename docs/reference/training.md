# 04. Training

Source of truth: `source/safe_locomotion/safe_locomotion/tasks/g1/rsl_rl_ppo_cfg.py`
(`BaseV1PPORunnerCfg` for v1, which only changes `max_iterations` from `BasePPORunnerCfg`).

## PPO settings

| Setting | Value | Meaning |
|---|---|---|
| `num_steps_per_env` | 24 | Steps each robot takes per iteration |
| `max_iterations` | 15000 (v1), 10000 (v0) | Iterations per run |
| `save_interval` | 100 | Save a checkpoint every 100 iterations (plus the final one) |
| `clip_actions` | 10.0 | Actions clipped to +-10 before use |
| `empirical_normalization` | False | No running normalisation of observations |
| `init_noise_std` | 1.0 | Starting exploration noise of the actions |
| `noise_std_type` | "log" | Noise std is learned as log(std), so it can never go negative |
| `actor_hidden_dims` / `critic_hidden_dims` | [512, 256, 128] | Network layer sizes (MLP) |
| `activation` | elu | Activation function |
| `value_loss_coef` | 1.0 | Weight of the critic's loss |
| `use_clipped_value_loss` | True | Limit how far the critic moves per update |
| `clip_param` | 0.2 | PPO clip: limit how far the policy moves per update |
| `entropy_coef` | 0.01 | Small bonus for keeping some exploration |
| `num_learning_epochs` | 5 | Passes over each batch |
| `num_mini_batches` | 4 | Batch split into 4 parts per pass |
| `learning_rate` | 1e-3 (start) | Step size |
| `schedule` | adaptive | Step size raised or lowered to keep the policy change near `desired_kl` |
| `desired_kl` | 0.01 | Target size of each policy change |
| `gamma` | 0.99 | Discount: how much future reward counts |
| `lam` | 0.95 | GAE lambda: bias/variance trade-off of the advantage estimate |
| `max_grad_norm` | 1.0 | Gradient clipping |

## One iteration

1. **Collect:** 4096 robots x 24 steps = **98,304 samples**.
2. **Learn:** 5 epochs x 4 minibatches (24,576 samples each) = **20 gradient updates**.
3. **Discard:** PPO is on-policy, so the samples are thrown away and the next iteration collects new ones.

Timing (Baseline-v1 seed 0 logs): about 2.8 s collecting + 0.13 s learning, so **about 3 s per iteration**.
15,000 iterations took **12.55 h** (`runs/runs.csv`). Expect 12-13 h per run on the same machine.

## Comparison with the paper

**Same:** 4096 robots x 24 steps per batch, 5 epochs, 4 minibatches, clip 0.2, gamma 0.99, lambda 0.95,
entropy 0.01, adaptive learning rate with desired KL 0.01, 20 s episodes, 50 Hz policy, the
distance-based terrain curriculum with random row after the top.

**Different:**

| | Paper (Rudin et al.) | Ours |
|---|---|---|
| Robot | ANYmal quadruped | G1 humanoid, 29 joints |
| Reward | 9 terms (Table 2) | Unitree's set plus our fixes, 20 active terms ([rewards](rewards.md)) |
| Commands | Constant during an episode | Resampled every 10 s, with a speed curriculum |
| Terrain types | 5: flat, slope, rough, discrete obstacles, stairs | 3: flat, stairs, ramp (ascending pits only) |
| Policy sees base linear velocity | Yes | No (critic only) |
| Terrain height scan | 108 points | 187 points (17 x 11) |
| Base contact | Ends the episode | Only penalised and counted |
| Pushes | Every 10 s, up to +-1 m/s | Every 5 s, up to +-0.5 m/s (x and y) |
| Friction | 0.5 to 1.25 | 0.3 to 1.0 (effective) |

## Commands

Run from the repo root with the Isaac Lab venv active (`D:\rl\.venv\Scripts\Activate.ps1`).

**Train** (logs go to `logs\rsl_rl\safeloco_g1_baseline_v1\<timestamp>_<run_name>\`):

```powershell
python scripts\rsl_rl\train.py --headless --task SafeLoco-G1-Baseline-v1 --seed 0 --run_name baseline_seed0
```

**Smoke test** (a few iterations with few robots, to check that a change runs; delete the folder after):

```powershell
python scripts\rsl_rl\train.py --headless --task SafeLoco-G1-Baseline-v1 --seed 0 --num_envs 256 --max_iterations 5 --run_name smoke
```

**Resume** (loads `model_<N>.pt` and the matching `curriculum_<N>.pt`, so terrain rows and command ranges
continue where they were):

```powershell
python scripts\rsl_rl\train.py --headless --task SafeLoco-G1-Baseline-v1 --seed 0 --resume --load_run <run folder> --checkpoint model_5000.pt --max_iterations 10000
```

- `--max_iterations` on resume is the number of **additional** iterations (rsl_rl continues counting
  from the checkpoint's iteration). Resuming from 5000 without it would run to 20,000.
- A resumed run writes to a **new** run folder.

## Habits

- **Commit before launching.** `train.py` records the commit, branch and "dirty" flag in
  `params/git.yaml` and the uncommitted diff in `params/git.diff`. A clean commit means the run can be
  reproduced exactly.
- **Log right after finishing**, before changing any code:
  `python scripts\log_run.py --variant Baseline --run_dir logs\rsl_rl\safeloco_g1_baseline_v1\<run folder> --storage "<backup link>"`.
- Use seeds 0, 1, 2. Never seed 1234567 (reserved for eval).
- A new variant gets its own env config class and task id, and `scripts\compare_env_yaml.py` must show
  only the intended differences from Baseline ([logging_and_tools](logging_and_tools.md)).
