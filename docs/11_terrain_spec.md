# Held-Out Evaluation Spec

## Robot

- Unitree G1 (29-dof), trained and evaluated in Isaac Lab using the velocity task from unitree_rl_lab. The policy is blind (no height scan), like the original paper.
- The default G1 velocity task generates flat terrain only. A terrain curriculum term exists but there is nothing to climb. Stairs and slope sub-terrains must be added to the training terrain generator for Baseline and every variant.
- Eval uses the same robot model and the same velocity task config as training. Only the terrain, friction, commands and termination rule are overridden by this spec.
- The training terrain curriculum is disabled at eval.

## 1. Terrain types

| ID | Type | Difficulty parameter |
|----|------|----------------------|
| T1 | Flat | none (single level) |
| T2 | Stairs, ascending | step height |
| T3 | Ramp, ascending | slope angle |

Terrain outside this list is not part of the main results. Any unseen terrain type for robustness testing goes in a separate set and is specified in a later revision.

## 2. Levels

Sources for these values: section 11 (R1, R3, R4, R5).

| Type | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|------|----|----|----|----|----|----|----|
| Flat | flat | - | - | - | - | - | - |
| Stairs: step height (m) | 0.03 | 0.06 | 0.09 | 0.12 | 0.15 | 0.18 | 0.21 |
| Ramp: slope (deg) | 2.9 | 4.8 | 10 | 15 | 20 | 25 | 30 |

- Stairs heights are scaled for the G1: the task's foot clearance reward targets 0.10 m and the policy is blind. L5 and L6 are deliberately very hard so the top cells are not solved by every variant, which would hide differences between curricula. Expect low success there; that is intended.
- Ramp levels run from gentle to severe. L0 is a 1:20 slope (2.9 deg) and L1 is a 1:12 slope (4.8 deg), the maximum slope allowed for ADA-compliant wheelchair ramps. L2 to L6 (10 to 30 deg) go far beyond any accessibility standard, up to a severe slope for a legged robot. 30 deg is a first guess at the ceiling and is recalibrated after the first Baseline evaluation.
- Friction limit on ramps: a foot cannot hold on a slope where tan(slope) is greater than mu. Ramp cells where tan(slope) is greater than the friction value (mu 0.2 at 15 deg and above, mu 0.4 at 25 deg and above) are physically very hard for any policy. They are still run, but flagged friction-limited and kept out of variant comparisons in the main results.
- Recalibration: stairs and ramp levels are still estimates for a blind G1. Recalibrate them after the first Baseline evaluation, based on the success rates seen at each level. The 30 deg ramp in particular may be too steep for the G1's small feet.

- Stairs: step width 0.30 m at every level.
- Patch size: 8 m x 8 m. Robots spawn 0.5 m inside the patch edge, facing the direction of travel.
- Terrain is generated from the eval seed (section 6), never from a training seed.
- These values are fixed by this spec even if the training curriculum used different ranges. Where training did not cover a level, the result is simply reported as out-of-distribution.

## 3. Friction

Sources for these values: section 11 (R1, R3, R6).

Friction is a full second axis, crossed with every terrain type and level.

| ID | Static friction mu |
|----|--------------------|
| F0 | 0.20 |
| F1 | 0.40 |
| F2 | 0.60 |
| F3 | 0.80 |
| F4 | 1.00 |
| F5 | 1.25 |

- Set dynamic friction equal to static friction. Restitution is 0.
- The G1 task uses the multiply friction combine mode, so effective friction is the product of the ground and body coefficients. At eval, set the ground coefficient to the table value and every robot body coefficient to 1.0, so the table value is the effective friction. Do not apply the table value to both.
- Friction is constant within an episode. No randomization at eval (the training startup randomization of body friction is off).
- Training range, from the G1 task config: effective friction 0.3 to 1.0. F0 (0.20) and F5 (1.25) are out of range. F1 to F4 (0.40 to 1.00) are in range. The tag affects only how results are labeled in the report, not which cells are run.

## 4. Test grid

Each cell = terrain type x level x friction x command.

- Terrain/level combinations: 1 (flat) + 7 (stairs) + 7 (ramp) = 15
- Friction values: 6
- Cells per command: 15 x 6 = 90
- Commands: 4 (section 5)
- Total cells: 360
- Episodes per cell: 30
- Total episodes per checkpoint: 10,800

Run in parallel in simulation, this is small compared with training, so the full grid is required for every checkpoint. No cell may be skipped.

Termination and timing:
- Episode ends at the first of: fall, 20 s elapsed, or 6 m of net base displacement from the spawn point.
- Fall means the training terminations: base height below 0.2 m or base tilt beyond 0.8 rad. The G1 task has no contact termination, so a torso or knee contact alone is counted as an undesired contact, not a fall.
- Random pushes are off in the main grid. The training task pushes the robot every 5 s by up to 0.5 m/s, so pushes belong in the robustness tests and should go beyond that magnitude.
- Curriculum is disabled. Each robot is pinned to its assigned cell for the whole episode.

## 5. Commanded velocities

Sources for these values: section 11 (R1, R3).

Constant for the whole episode.

| ID | vx (m/s) | vy (m/s) | yaw rate (rad/s) |
|----|----------|----------|------------------|
| C1 | 0.5 | 0.0 | 0.0 |
| C2 | 1.0 | 0.0 | 0.0 |
| C3 | 0.0 | 0.3 | 0.0 |
| C4 | 0.5 | 0.0 | 0.2 |

All commands are within the training limits of the G1 task (vx -0.5 to 1.0, vy +-0.3, yaw rate +-0.2). C2 sits at the upper edge. Command resampling and the command curriculum are disabled at eval.

## 6. Seeds and reproducibility

- Eval terrain seed: 1234567. No training run may use this seed.
- Spawn positions and per-episode randomness derive from the eval seed and the cell index.
- All variants see identical terrain, friction and commands.
- Every eval run saves: this spec version, the eval seed, the Isaac Lab version, the checkpoint path and the training seed.

## 7. Required per-episode log fields

The eval harness writes one row per episode with exactly these fields. B's safety score must be computed from them. B may log additional fields but may not rename or redefine these.

| Field | Type | Definition |
|-------|------|------------|
| variant | string | Baseline, RewardPenalty, HardGate, SoftScore or Adaptive |
| train_seed | int | Training seed of the checkpoint |
| terrain | string | flat, stairs or ramp |
| level | int | 0 to 6 for stairs and ramp, 0 for flat |
| friction | float | Static friction mu |
| command | string | C1 to C4 |
| fell | bool | True if the base-height or bad-orientation termination triggered |
| joint_limit_violations | int | Count of timesteps with any joint position or velocity limit exceeded |
| undesired_contacts | int | Count of timesteps with contact force above 1 N on any body whose name does not contain "ankle" (same rule as the training undesired-contacts reward; torso, pelvis, hip, knee and hand contacts all count) |
| path_length_m | float | Sum of per-step base displacement in the horizontal plane |
| tracking_error | float | Mean norm of (commanded - actual) base velocity (vx, vy, yaw rate) over the episode |
| episode_steps | int | Number of simulation steps in the episode |

## 8. Metrics

Computed per cell, then per training seed.

| Metric | Definition |
|--------|------------|
| Success rate | Fraction of episodes with fell = False |
| Fall rate | 1 minus success rate |
| Joint-limit violations per meter | Sum of violations divided by sum of path_length_m, over non-fallen episodes |
| Undesired contacts per meter | Same, using undesired_contacts |
| Velocity tracking error | Mean of tracking_error over non-fallen episodes |
| Path length | Mean path_length_m over all episodes |

Per-meter rates exclude fallen episodes. Fall rate carries that information separately.

Training-side metrics (highest terrain level reached, time to reach it) come from training logs, not from eval.

## 9. Aggregation and statistics

- Unit of replication is the training seed. Average over episodes within a cell first, then across seeds.
- Report mean and 95 percent confidence interval across seeds (3-5 seeds).
- Cells where a variant has no non-fallen episodes show per-meter metrics as undefined, not zero.
- Required plots: violations vs terrain level (one line per variant), fall-rate heatmap (level x friction) per variant, capability-vs-safety Pareto plot.

## 10. Requirements by role

- A (Infrastructure): The eval environment must support per-robot fixed (terrain, level) assignment, constant commands, per-environment friction override, and the termination rule in section 4. Add stairs and slope sub-terrains to the training terrain generator (the default G1 task is flat only) and report the final training terrain parameters to C by Oct 30.
- B (Curriculum core): Compute the safety score from the section 7 fields. Report any needed extra field to C before Nov 6.
- D (Variants and robustness): Friction wrappers must implement section 3 exactly (ground = table value, robot bodies = 1.0, dynamic = static, restitution 0). Push, payload and unseen-terrain tests are layered on top of this grid and use the same log schema.
- C (Evaluation): Owns this spec, the harness, the metrics and all plots. Issues revisions.

## 11. Rationale and sources

Each terrain feature in this spec is listed below with the reason for it and the source. R-numbers refer to the reference list at the end of this section. "Our choice" means there is no external source and the value is a design decision by C. Source values were read on Oct 27, 2026.

| Feature | Value in this spec | Motivation | Source |
|---------|--------------------|------------|--------|
| Robot and simulator | Unitree G1 (29-dof), Isaac Lab | unitree_rl_lab provides a G1 velocity task on Isaac Lab, which is the maintained path since the original Isaac Gym is deprecated. | R2, R3 |
| Terrain families | Flat, stairs, ramp (T1 to T3) | The original curriculum uses five procedurally generated terrain types: flat, sloped, randomly rough, discrete obstacles and stairs. We keep the three that are controlled by one difficulty value. Rough and obstacle terrain are left out to keep the grid small (our choice). Isaac Lab provides flat, pyramid stairs and pyramid slope sub-terrains. | R1 Sec 3.1; R4 |
| Held-out terrain | Separate eval seed, curriculum off | The project plan requires a fixed held-out set separate from training. | R6 (proposal, Experiments and evaluation; timeline, C Oct 27-30) |
| Stairs as the main stress terrain | Stairs get 7 levels and the Baseline vs HardGate videos | The project hypothesis is that distance-only promotion rewards reckless gaits, with the proposal's own example being scrambling up stairs on the knees or hitting joint limits. The plan also asks for side-by-side Baseline vs HardGate stair videos. Stairs are therefore where the safety gate should show its effect. | R6 (proposal, Proposed improvement and Key plots) |
| Stairs direction | Ascending only | In the original, descending stairs and slopes are learned earlier, while climbing stairs needs more training iterations, so ascending is the direction that separates policies. Descending can be added later. | R1 Sec 3.1 |
| Stairs step width | 0.30 m | The original stairs use 0.3 m step width. | R1 Fig 2 |
| Stairs height range | 0.03 to 0.21 m, 7 levels | The original raises stair height from 5 cm to 20 cm. ANYmal succeeded nearly 100 percent up to 0.2 m, which the authors describe as close to its kinematic limits. The G1 policy is blind and its foot clearance reward targets 0.10 m, so heights are scaled down. Exact values are our choice and are recalibrated after the first Baseline evaluation. | R1 Sec 3.1, 4.2; R3 |
| Stairs top levels | L5 and L6 expected to be mostly unsolved | Avoids a ceiling effect at the top level, where every variant would score about the same. | Our choice |
| Ramp gentle end | 1:20 (2.9 deg) and 1:12 (4.8 deg) | The ADA Standards treat accessible-route slopes steeper than 5 percent (1:20) as ramps (section 303.4), and set 1:12 as the maximum ramp running slope (section 405.2). | R5 |
| Ramp severe end | Up to 30 deg | The original raises slope from 0 to 25 deg, and ANYmal could no longer climb above 25 deg. 30 deg is deliberately past that limit and is likely infeasible for the G1, so the top levels will probably show a floor effect. Recalibrate after Baseline. | R1 Sec 3.1, 4.2 |
| Ramp middle levels | 10, 15, 20, 25 deg | Evenly spaced between the ADA maximum and the severe end. | Our choice |
| Friction values | 0.2, 0.4, 0.6, 0.8, 1.0, 1.25 | The original randomizes ground friction in the range 0.5 to 1.25. The G1 task randomizes body friction in the range 0.3 to 1.0 against a ground coefficient of 1.0. The grid spans both ranges, with 0.2 below both and 1.25 above the G1 range. The plan asks for friction outside the training range in robustness tests. | R1 Sec 3.3; R3; R6 |
| Friction-limited ramp cells | Flag cells where tan(slope) is greater than mu | Elementary statics: a foot at rest on an incline needs tan(slope) less than or equal to mu. Derived by C. | Our derivation |
| Patch size and layout | 8 m x 8 m | The original tiles and the G1 task both use 8 m squares. The original arranges slopes and stairs as pyramids and starts robots at the center. This spec starts robots 0.5 m from the patch edge facing the direction of travel so that every robot meets the same obstacle (our choice). | R1 Sec 3.1; R3 |
| Constant commands | Fixed within an episode | The original holds commands constant during an episode and evaluates with a fixed forward command (0.75 m/s with a small random side command). Our command set (C1 to C4) stays inside the G1 task's command limits. | R1 Sec 3.1, Fig 5; R3 |
| Episode length | 20 s | Both the original and the G1 task use 20 s episodes. | R1 Sec 2.2.1; R3 |
| Fall definition | Base height below 0.2 m or tilt beyond 0.8 rad | These are the G1 task's termination terms. The G1 task has no base-contact termination, unlike the original, where base contact resets the robot and counts as failure in evaluation. The project plan's safety score also lists fall or base-contact termination, so this is a deliberate deviation: for the G1, torso and pelvis contact is captured by the undesired-contacts count instead. | R3; R1 Sec 3.2, 4.2; R6 (proposal, safety score) |
| Undesired contacts | Any non-ankle body, above 1 N | Same rule as the G1 task's undesired-contacts reward. The original penalizes knee, shank and foot-on-vertical-surface contacts as collisions. | R3; R1 Sec 3.2 |
| Pushes | Off in the main grid | Training pushes the robot every 5 s by up to 0.5 m/s (G1 task) or every 10 s by up to 1 m/s (original). Pushes are off in the main grid so results compare cleanly, and are tested in the robustness set (our choice). | R3; R1 Sec 3.3 |

### References

- R1: N. Rudin, D. Hoeller, P. Reist, M. Hutter. "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning." Proceedings of the 5th Conference on Robot Learning (CoRL 2021), PMLR 164:91-100, 2022. https://proceedings.mlr.press/v164/rudin22a.html (arXiv:2109.11978, https://arxiv.org/abs/2109.11978). Section and figure numbers follow the arXiv version.
- R2: Unitree Robotics, GitHub organization page (lists unitree_rl_lab with Isaac Lab velocity tasks for Go2, H1 and G1-29dof). https://github.com/unitreerobotics
- R3: Unitree Robotics, unitree_rl_lab, G1 29-dof velocity task config (velocity_env_cfg.py), main branch, read Oct 27, 2026. https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py . Pin a commit hash before the eval config is frozen.
- R4: Isaac Lab documentation, isaaclab.terrains. API listing: https://isaac-sim.github.io/IsaacLab/v3.0.0-beta/_sources/source/api/lab/isaaclab.terrains.rst . Terrain generator source: https://isaac-sim.github.io/IsaacLab/v2.2.1/_modules/isaaclab/terrains/terrain_generator.html
- R5: U.S. Access Board, "Guide to the ADA Accessibility Standards, Chapter 4: Ramps and Curb Ramps" (explains 2010 ADA Standards sections 303.4, 405.2 and 405.6). https://www.access-board.gov/ada/guides/chapter-4-ramps-and-curb-ramps/
- R6: Project documents: "Safety-Gated Terrain Curriculum for Legged Locomotion" (Oct 7, 2026) and "RL Final Project: Team Timeline (Oct 27 - Nov 30)" (Oct 27, 2026).