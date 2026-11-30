# 01. Project overview

## The question

When should a robot move to harder terrain during training?

Rudin et al. promote a robot when it **walks far enough** (out of its 8 m terrain tile). A robot can do that
while hitting its joint limits, banging its knees on the stairs, or nearly falling. We test whether
promoting only when the robot walks far **and safely** gives safer policies, and how much capability
(highest terrain solved, speed) that costs.

## Base paper

N. Rudin, D. Hoeller, P. Reist, M. Hutter, *Learning to Walk in Minutes Using Massively Parallel Deep
Reinforcement Learning*, CoRL 2021 (PMLR 164). [arXiv:2109.11978](https://arxiv.org/abs/2109.11978).

Their robot is a quadruped (ANYmal). Ours is the **Unitree G1 humanoid, 29 joints**, simulated in
**Isaac Lab 2.3.0** (Isaac Sim 5.1). Our task started from Unitree's G1 velocity task in
[unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (commit `4960b84`); see
[07_changes_vs_upstream.md](07_changes_vs_upstream.md).

## Variants

All variants train from scratch. Each one is identical to Baseline except for one change. Every variant uses
the terrain curriculum and the speed curriculum; only the promotion rule (or RewardPenalty's rewards) differs.

| Variant | Promotion rule | Reward | Why it exists | Code status |
|---|---|---|---|---|
| **Baseline** | Distance only: walked > 4 m (Rudin's rule) | Unitree set + our fixes | Baseline | `SafeLoco-G1-Baseline-v1` |
| **RewardPenalty** | Same as Baseline | Baseline with `dof_pos_limits` and `undesired_contacts` x10 | Separates "safer reward" from "safer curriculum" | Run (seed 0) |
| **HardGate** | Distance > 4 m **and** every safety threshold met (hard gate) | Same as Baseline | Main idea | Run (seed 0) |
| **SoftScore** | Weighted score of distance and safety | Same as Baseline | Soft version of HardGate | Run (seed 0) |
| **Adaptive** (optional) | Safety thresholds tighten as the level rises | Same as Baseline | Level-dependent gate | Run (seed 0) |

All five variants are implemented and trained (seed 0 only). Thresholds, multipliers and results are in
[10_results.md](10_results.md), which is the authoritative record.

## Plan

- **Seeds:** originally planned 0, 1, 2 for Baseline, RewardPenalty, HardGate, SoftScore (12 runs). **Actual: seed 0 only, for Baseline, RewardPenalty, HardGate, SoftScore, Adaptive.** Seed `1234567` is reserved for the
  eval terrain and is never used for training.
- **Length:** 15,000 iterations per run (`max_iterations = 15000` in `rsl_rl_ppo_cfg.py`, v1), about
  12.5 h on one GPU.
- **Checkpoint rule:** always use the **final** checkpoint, `model_14999.pt`. Never pick a checkpoint
  based on eval results. (Checkpoints are saved every 100 iterations plus at the end; numbering starts at
  0, so the last one is 14999.)
- **Main results:** evaluate each final checkpoint on the held-out grid in
  [terrain_spec.md](11_terrain_spec.md) (terrain x level x friction x command, eval seed 1234567).
- **Training-side results:** the "terrain level over training" curves come from the TensorBoard logs
  ([05](05_logging_and_tools.md)).

## Glossary

| Term | Meaning here |
|---|---|
| Iteration | One round of "4096 robots each take 24 steps, then PPO learns from those 98,304 samples". |
| Step | One policy decision, every 0.02 s (50 Hz). |
| Episode | One life of one robot: up to 20 s (1000 steps), or until it falls. |
| Seed | Random-number seed of a training run. Different seeds = independent repeats of the same experiment. |
| Checkpoint | Saved network weights, `model_<iter>.pt`. The actor part of it *is* the walking policy. |
| Curriculum | Making the task harder as the robot gets better. We have two: terrain rows and command speed. |
| Promotion / demotion | At the end of an episode a robot moves one terrain row up (harder) or down (easier). |
| Row | Difficulty level of the terrain grid, 0 (easiest) to 9 (hardest). "Terrain level" = row. |
| Terrain type | Column group of the grid: flat, stairs or ramp. A robot keeps its type for the whole run. |
| Actor / critic | Actor: network that picks actions (the policy). Critic: network that predicts future reward, used only during training. |
| PPO | Proximal Policy Optimization, the RL algorithm (rsl_rl implementation). |
| Baseline | The method we compare against (Baseline), not a first version we build on. |
