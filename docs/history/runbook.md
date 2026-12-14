# RUNBOOK: what to run, in order

Everything below needs the GPU machine with the Isaac Lab venv (see docs/reference/setup.md "Tested setup"). Code written so far for RewardPenalty/HardGate/SoftScore/Adaptive has **never been run**; step 1 exists to catch mistakes cheaply. Run commands from the repo root in PowerShell.

```powershell
D:\rl\.venv\Scripts\Activate.ps1
cd D:\rl\safe-locomotion
git fetch; git checkout curriculum/variants      # or main once merged
uv pip install -e source\safe_locomotion
```

## 1. Smoke test every variant (about 5 min each)

```powershell
foreach ($v in "Baseline","RewardPenalty","HardGate","SoftScore","Adaptive") { .\scripts\run_variant.ps1 -Variant $v -Seed 0 -Smoke }
```

Pass = no traceback. If one fails, send the traceback to the Curriculum owner; do not edit thresholds to "fix" it.
Likely trouble spots: `terrain_levels_safety_gated` (HardGate/SoftScore/Adaptive), `RewardsRewardPenaltyCfg.__post_init__` (RewardPenalty).

Then confirm each variant differs from Baseline-v1 only in its intended piece. Train 2-iteration Baseline once, then compare run folders:

```powershell
python scripts\compare_env_yaml.py logs\rsl_rl\safeloco_g1_baseline_v1\<baseline run> logs\rsl_rl\safeloco_g1_hardgate_v1\<hardgate run> --ignore seed run_name experiment_name
```

Expected differences: RewardPenalty = `rewards.dof_pos_limits.weight`, `rewards.undesired_contacts.weight`. HardGate/SoftScore/Adaptive = `curriculum.terrain_levels.func` and `.params` only. Anything else is a bug.

## 2. Decide the thresholds (Curriculum owner, before the real runs)

The numbers in `velocity_env_cfg.py` (HardGate/SoftScore/Adaptive 5 % joint-limit and 0.5 % contact step fractions in `SAFETY_GATE_THRESHOLDS`, SoftScore score 0.75, Adaptive tighten 0.6, RewardPenalty weights -50/-10, i.e. x10) are guesses. Using the most recent full Baseline-v1 run's TensorBoard:

1. Look at `Curriculum/terrain_levels/stairs/ep_joint_pos_limit_steps`, `ep_joint_vel_limit_steps`, `ep_contact_steps` (mean steps per 1000-step episode at reset).
2. Pick thresholds so HardGate would have blocked roughly a third to a half of Baseline's promotions. In HardGate's first 1000 iterations `Curriculum/terrain_levels/frac_blocked` / `frac_far` should be about 0.3-0.5; near 1.0 means the gate stalls the curriculum (loosen it), near 0 means it does nothing (tighten it).
3. Write the chosen values and the reason in docs/study/experiments.md, commit, then freeze. All variants and seeds must use the same final values.

Note the Baseline-v1 baseline is the reference. The earlier v0 Baseline run reached only mean level about 2.6 after 10k iterations, so check that Baseline-v1 actually climbs before spending compute on the others.

## 3. Real runs (3 seeds minimum, 5 if time allows)

Each run takes roughly 3-8 h on one GPU (Baseline-v0 took 3-8 h for 10k iterations; v1 is 15k). One variant-seed per command; it trains, logs to `runs/runs.csv`, and sweeps the final checkpoint:

```powershell
foreach ($s in 0,1,2) { .\scripts\run_variant.ps1 -Variant Baseline -Seed $s }
foreach ($s in 0,1,2) { .\scripts\run_variant.ps1 -Variant RewardPenalty -Seed $s }
foreach ($s in 0,1,2) { .\scripts\run_variant.ps1 -Variant HardGate -Seed $s }
foreach ($s in 0,1,2) { .\scripts\run_variant.ps1 -Variant SoftScore -Seed $s }
# optional: Adaptive
```

Split across machines by variant. Different people may run different variants, but the code commit and thresholds must be identical. Seed 1234567 is reserved for held-out eval terrain; the script refuses it. Checkpoints are not in git: upload `logs\rsl_rl\...\<run>` to the shared drive and put the link in the `storage` column of `runs/runs.csv` (`log_run.py --storage`).

Commit `runs/runs.csv` and `outputs/sweeps/*.csv` (the latter is gitignored; copy the CSVs to a shared folder instead and collect them in one place).

## 4. Analysis (any machine, no GPU)

```powershell
pip install pandas scipy matplotlib tensorboard
# put all <Variant>_s<seed>.csv sweep files in outputs\sweeps\
python scripts\analysis\aggregate_sweeps.py --indir outputs\sweeps --outdir outputs\report
python scripts\analysis\plot_training.py --tag stairs/level_mean --reach 4 --out outputs\report\stairs_level_vs_iter.png `
    --run Baseline=logs\rsl_rl\safeloco_g1_baseline_v1\<run> --run Baseline=<run> --run HardGate=<run> --run SoftScore=<run> --run RewardPenalty=<run>
python scripts\analysis\plot_training.py --tag frac_blocked --out outputs\report\frac_blocked.png --run HardGate=<run> --run SoftScore=<run>
```

Produces: `jl_per_m_vs_level.png`, `contact_per_m_vs_level.png`, `fall_rate_vs_level.png`, `distance_vs_level.png`, `pareto.png`, `summary_overall.csv`, `summary_by_row.csv`, and the terrain-level-over-training plots. These are the plots promised in the proposal.

## 5. Videos for the talk (Baseline vs HardGate on stairs)

```powershell
python scripts\rsl_rl\play.py --task SafeLoco-G1-Baseline-v1 --checkpoint <Baseline model.pt> --headless --video --video_length 500 --num_envs 8 --terrain_type stairs --terrain_row 6
python scripts\rsl_rl\play.py --task SafeLoco-G1-HardGate-v1 --checkpoint <HardGate model.pt> --headless --video --video_length 500 --num_envs 8 --terrain_type stairs --terrain_row 6
```

Pick a row where Baseline gets up the stairs with visible knee scraping / joint-limit use and HardGate does not (the sweep CSV shows which rows have a joint-limit gap). Place the two clips side by side with any video editor.

## What is NOT done yet (needs a human decision or the real harness)

- **Official evaluation** (docs/reference/terrain_spec.md): held-out seed 1234567, friction grid, commands C1-C4, per-episode log with tracking error. `row_sweep.py` is only the quick proxy: constant 0.5 m/s, training terrain, no friction grid, **no velocity-tracking error**, and it averages in fallen robots (spec excludes them from per-meter rates). Until the harness exists the Pareto plot uses distance walked as the capability axis.
- **Robustness tests** (friction outside range, pushes, payload, unseen terrain).
- **Stretch** PPO-Lagrangian.
- The report and slides: `report/` has a LaTeX skeleton with the paper-summary text drafted; fill in results from step 4.
