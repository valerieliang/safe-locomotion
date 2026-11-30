# safe-locomotion

Safety-gated terrain curriculum for legged locomotion: robots are promoted to harder terrain only
when they walk **far and safely**. Base paper: Rudin et al., *Learning to Walk in Minutes Using
Massively Parallel Deep RL* (CoRL 2021). Robot: Unitree G1 (29-dof) in Isaac Lab.

## Headline results

Question: Rudin et al. promote a robot to harder terrain when it walks far enough. Does *also* requiring it to walk
**safely** (few joint-limit hits, no non-foot contacts, no falls) give a policy that is as capable but safer, and how does
that compare with just penalising unsafe behaviour harder in the reward?

**Short answer: the reward penalty (RewardPenalty) made the policy much safer at a capability cost; the safety gates (HardGate/SoftScore/Adaptive) did not
make it safer, and the strictest gate (Adaptive) made it worse. One seed per variant, so treat all differences as preliminary.**

Final checkpoint, `row_sweep.py` (50 robots per terrain type and row, one 20 s episode at 0.5 m/s, rows 0-9 averaged):


| Variant                       | Stairs: distance (m) | joint-limit steps / m | contact steps / m | fall rate | Ramp: distance (m) | joint-limit steps / m | fall rate |
| ------------------------------- | ---------------------- | ----------------------- | ------------------- | ----------- | -------------------- | ----------------------- | ----------- |
| Baseline (baseline)                 | 7.44                 | 2.51                  | 0.195             | 0.0 %     | 7.51               | 4.82                  | 0.6 %     |
| RewardPenalty (x10 reward penalties)     | 5.38                 | **0.49**              | **0.019**         | 0.8 %     | 6.22               | **0.77**              | 0.4 %     |
| HardGate (hard gate)                | 7.49                 | 6.88                  | 0.279             | 0.8 %     | 7.67               | 8.79                  | 1.8 %     |
| SoftScore (soft score)               | 7.19                 | 6.73                  | 0.309             | 3.6 %     | 7.66               | 7.03                  | 4.2 %     |
| Adaptive (gate tightens with level) | 7.07                 | 12.13                 | 0.321             | 9.6 %     | 7.57               | 12.40                 | 5.2 %     |

Mean terrain level reached in training (last 100 iterations), stairs / ramp / flat:
Baseline 4.78 / 4.56 / 5.45, RewardPenalty 2.91 / 3.81 / 5.30, HardGate 3.13 / 4.42 / 5.44, SoftScore 3.53 / 5.18 / 5.91, Adaptive 2.45 / 4.17 / 5.47.

What the numbers say:

- **RewardPenalty vs Baseline:** ~5x fewer joint-limit steps per metre on stairs, ~6x on ramps, ~10x fewer contact steps on stairs. Cost: 28 % less
  stairs distance (5.4 vs 7.4 m) and a lower final stairs level (2.9 vs 4.8).
- **HardGate/SoftScore/Adaptive vs Baseline:** the same distance walked (stairs 7.1-7.5 m vs 7.4 m) but **more** joint-limit steps per metre
  (stairs 6.9 / 6.7 / 12.1 vs 2.5), also on easy rows. Falls are higher too, mostly on the hardest rows.
- **The gates were active**, not dormant: from ~4k iterations on, 56-59 % of resetting robots were far enough for Baseline's rule and
  18-22 % of them were refused by the gate (about a third of would-be promotions). They slowed the curriculum (lower
  stairs level for HardGate/Adaptive) without making the policy safer.
- **Training-time tracking and survival were the same for all five** (tracking reward 0.83-0.85, episode length ~997/1000).
- **Per terrain type, progress differs a lot:** flat levels plateau by ~6k iterations while stairs and ramp
  are still rising at 15k (Baseline run notes). That motivates an adaptive terrain-allocation extension (re-assigning environments to terrain types by unmet competence), which is **not implemented**.

Why gating may not help (hypotheses, not tested): the gate changes only *which terrain a robot is sent to*, never the reward,
so the policy gets no gradient against joint-limit use; and Baseline's reward already penalises joint limits (-5) and contacts (-1), so a
distance-only Baseline is already fairly safe. A 5 % joint-limit threshold sits near Baseline's own average (~40 steps of 1000), so the gate
only trims the tail.

### Caveats

- One training seed per variant: no confidence intervals. SoftScore was resumed once after a crash at iteration 5,300 (curriculum state restored).
  HardGate was trained on a teammate's GPU (same commit and settings, not bit-identical simulation).
- The sweep is a **proxy**: training terrain, constant 0.5 m/s command, fallen robots included in per-metre rates. The held-out
  evaluation in [`docs/11_terrain_spec.md`](docs/11_terrain_spec.md) (seed 1234567, friction grid, velocity-tracking error) has **not** been run.
- **Unexplained:** on ramp row 0 (the easiest) every gated variant has falls and no other variant does: survival HardGate 92 %, SoftScore 80 %, Adaptive 58 %,
  vs 100 % for Baseline/RewardPenalty. It is systematic. Look at a video before claiming anything about it.
- Thresholds (5 % joint-limit, 0.5 % contact, SoftScore score 0.75, Adaptive tightening 0.6, RewardPenalty x10) are first guesses informed by Baseline logs, not tuned.

Full tables, plots, per-row sweeps and the run list are in [docs/10_results.md](docs/10_results.md) (rebuild with `scripts/build_results.py`).

Definitions of each experiment (Baseline, RewardPenalty, HardGate, SoftScore, Adaptive): [docs/09_experiments.md](docs/09_experiments.md).

## Contributions

1. **Isaac Lab port of Rudin-style massively parallel PPO with a terrain curriculum, on a 29-dof humanoid** (G1) instead of a quadruped,
   using the paper's deployed setting (4096 envs x 24 steps, 5 epochs, 4 mini-batches, gamma 0.99, lambda 0.95) and a perceptive
   policy (187-ray height scan) on flat / stairs (3-21 cm) / ramps (2.9-30 deg) with 10 difficulty rows.
2. **Safety instrumentation that provably does not change learning:** per-episode joint-limit, contact, fall and distance counters,
   registered as a zero-valued reward term. A 2-iteration run with and without them gives bit-identical losses, rewards and episode lengths.
3. **Three safety-gated promotion rules** (HardGate hard gate, SoftScore soft score, Adaptive level-dependent gate) and a **reward-penalty control (RewardPenalty)** that separates
   "safer curriculum" from "safer reward". Each variant differs from Baseline by one setting, verified with `compare_env_yaml.py`.
4. **Gate diagnostics** (`frac_far`, `frac_blocked`) showing how often each gate overrode Baseline's promotion decision.
5. **Reproducibility tooling:** curriculum state saved and restored with every checkpoint (used to resume SoftScore), run records with the code commit
   in `runs/runs.csv`, and a held-out evaluation spec ([`docs/11_terrain_spec.md`](docs/11_terrain_spec.md)).
6. **An empirical negative result**: promotion gating alone did not improve safety here, whereas increasing reward penalties did.

## Layout

```
source/safe_locomotion/safe_locomotion/
  assets/unitree.py            G1 robot config (from unitree_rl_lab)
  tasks/__init__.py            task registration (one task id per variant)
  tasks/g1/velocity_env_cfg.py the Baseline task: scene, terrain, commands, obs, rewards, curriculum
  tasks/g1/rsl_rl_ppo_cfg.py   PPO settings (shared by all variants)
  tasks/mdp/                   reward / observation / command / curriculum functions (from unitree_rl_lab)
scripts/rsl_rl/train.py        train a task
scripts/rsl_rl/play.py         watch / record a trained policy, export policy.pt + .onnx
scripts/row_sweep.py            sweep a checkpoint over terrain type x row (v1)
scripts/log_run.py             append a finished run to runs/runs.csv
scripts/compare_env_yaml.py    prove two runs used identical settings
runs/runs.csv                  experiment record (checkpoints are NOT in git)
patches/                       historical patch on unitree_rl_lab (do not apply; see docs/07)
docs/                          all documentation (start at docs/README.md)
results/                       generated tables, plots, sweeps (explained in docs/10_results.md)
```

## Documentation

Everything lives in [docs/](docs/README.md): setup and commands ([00](docs/00_setup.md)), design ([01](docs/01_project_overview.md)-[05](docs/05_logging_and_tools.md)),
experiment definitions ([09](docs/09_experiments.md)), full results ([10](docs/10_results.md)), the run order ([12](docs/12_runbook.md)).

## Credits

Task, robot, and MDP code adapted from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
(Apache-2.0), built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
