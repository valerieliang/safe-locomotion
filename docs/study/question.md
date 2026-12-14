# The question

**How far can a terrain curriculum go on its own?** If the only thing that changes is which terrain each robot is
sent to, what can that change about the policy that comes out?

Rudin et al. promote a robot to harder terrain when it **walks far enough**. A robot can do that while hitting its
joint limits, banging its knees on stairs, or nearly falling. That gives a clean probe: make the promotion rule care
about those things, change nothing else, and see whether the behaviour follows. The curriculum changes the training
data the policy sees, but never adds a gradient against unsafe motion.

This is a test of where the lever stops working, not a proposal that safety-gated promotion improves policies.

## How the project got here

The project began with the hypothesis that safety-gated promotion would give safer policies at little cost. The runs
did not support it. The study is now framed around what that tests: the reach of curriculum-only changes. The
variants, thresholds and runs are unchanged, and were not designed afresh for this framing.

## What would count as an answer

| Outcome for the curriculum-only rules | Reading |
|---|---|
| Safer than the control, similar capability | the promotion rule alone can shape behaviour |
| Same as the control | the lever does not reach the behaviour |
| Worse than the control | changing where robots train can carry costs without the intended effect |

Observed: the third row, on one seed ([results.md](results.md)).

Two checks keep the answer from being trivial: the rules must actually override the control's decisions (they refused
about a third of promotions), and the safety measures must be movable at all (the reward reference moved them).

## Base paper

N. Rudin, D. Hoeller, P. Reist, M. Hutter, *Learning to Walk in Minutes Using Massively Parallel Deep
Reinforcement Learning*, CoRL 2021 (PMLR 164). [arXiv:2109.11978](https://arxiv.org/abs/2109.11978).

Their robot is a quadruped (ANYmal). Ours is the **Unitree G1 humanoid, 29 joints**, simulated in
**Isaac Lab 2.3.0** (Isaac Sim 5.1). Our task started from Unitree's G1 velocity task in
[unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) (commit `4960b84`); see
[changes_vs_upstream.md](../reference/changes_vs_upstream.md).

## Plan and what was run

- **Seeds:** originally planned 0, 1, 2. **Actual: seed 0 only.** Seed `1234567` is reserved for the eval terrain.
- **Length:** 15,000 iterations per run, about 12.5 h on one GPU.
- **Checkpoint rule:** always the final checkpoint, `model_14999.pt`. Never picked on eval results.
- **Evaluation:** the held-out grid in [terrain_spec.md](../reference/terrain_spec.md) has not been run; results use
  `row_sweep.py` on training terrain.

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
| Actor / critic | Actor: network that picks actions (the policy). Critic: predicts future reward, used only in training. |
| PPO | Proximal Policy Optimization, the RL algorithm (rsl_rl implementation). |
| Control | Baseline: the unchanged distance-only promotion rule everything is compared against. |
