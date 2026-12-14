# safe-locomotion

**How far can a terrain curriculum go on its own?** We change only the rule that decides *which terrain a robot
trains on next*, leave the reward and PPO untouched, and measure what that can and cannot change about how a
humanoid walks. Safety behaviour (joint-limit use, non-foot contacts, falls) is the probe.

This is a study of the limits of curriculum-only changes. It does **not** propose safety-gated promotion as a way to
improve a policy: in our runs it did not.

Base paper: Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep RL* (CoRL 2021).
Robot: Unitree G1 (29-dof) in Isaac Lab.

## Design

| Role | Variant | Promotion rule | Reward |
|---|---|---|---|
| Control | **Baseline** | walked far enough (Rudin et al.) | unchanged |
| Curriculum only | **HardGate** | far **and** every safety threshold met | unchanged |
| Curriculum only | **SoftScore** | weighted score of distance and safety | unchanged |
| Curriculum only | **Adaptive** | hard gate that tightens with terrain level | unchanged |
| Reference, not a curriculum | **RewardPenalty** | same as Baseline | safety penalties x10 |

The three curriculum-only rules are deliberately strong interventions: each refused about a third of the promotions
the control's rule would have granted. RewardPenalty shows that the safety measures *can* move on this robot, so a
flat or worse result from the rules is not just a metric that cannot change.

## Finding

![How far changing only the promotion rule goes](results/figures/summary/curriculum_limits.png)

- **No curriculum-only rule made the policy safer.** Averaged over terrain rows, all three had more joint-limit steps per metre than the control
  (stairs 6.9 / 6.7 / 12.1 vs 2.5, ramp 8.8 / 7.0 / 12.4 vs 4.8) and more falls. The gap is
  largest on the hardest rows.
- **Distance walked barely moved** (stairs 7.1-7.5 m vs 7.4 m), while the rules did slow progress on stairs
  (terrain level 2.5-3.5 vs 4.8). On ramps, SoftScore climbed higher than the control (5.2 vs 4.6).
- **Changing the reward did move safety** (stairs 0.5 joint-limit steps per metre), at a cost in distance (5.4 m).

So, in this setup, choosing *where* a robot trains was not a substitute for telling it *what* to avoid.

**How far to trust this:** one training seed per variant, one threshold setting per rule, and a proxy evaluation on
training terrain. It bounds what these three rules did here, not what every possible curriculum can do. Full numbers,
per-row figures and caveats: [docs/study/results.md](docs/study/results.md).

## Layout

```
docs/study/        the question, the variants, the results   <- start here
docs/reference/    environment, rewards, training, tools, setup
docs/history/      experiment log, decisions, original runbook
docs/course/       presentation talking points
results/figures/   summary/, by_terrain_row/, training/
results/data/      sweeps, training curves, tables, run list
runs/runs.csv      record of every training run (checkpoints are NOT in git)
scripts/           train, play, sweep, log runs
scripts/analysis/  rebuild tables and figures (no GPU needed)
source/            the Isaac Lab tasks
patches/           historical patch on unitree_rl_lab (do not apply)
```

## Rebuild the figures

```powershell
uv run --no-project --with pandas --with scipy --with matplotlib python scripts/analysis/build_results.py
```

## Credits

Task, robot, and MDP code adapted from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
(Apache-2.0), built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
