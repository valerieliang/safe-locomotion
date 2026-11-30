# 02. The environment (`SafeLoco-G1-Baseline-v1`)

Source of truth: `source/safe_locomotion/safe_locomotion/tasks/g1/velocity_env_cfg.py`
(classes `RobotEnvV1Cfg` and the v0 classes it inherits from). Terrain geometry comes from Isaac Lab
2.3.0 (`isaaclab/terrains/`).

**v0 vs v1 in one line:** v1 = v0 + a 187-ray height scan in the observations, per-type and safety
logging, curriculum state saved with checkpoints, and a fix so robots really start on row 0. Rewards,
terrain, commands, events and terminations are the same. v0 (`SafeLoco-G1-Baseline-v0`) stays registered so
old checkpoints still load.

## Terrain grid

`G1_STAIRS_RAMP_CFG`: 10 rows x 20 columns of 8 m x 8 m tiles, with a 20 m flat border around the grid.

| Columns | Type | Share | Robots (of 4096) |
|---|---|---|---|
| 0-3 | flat | 20% | 820 |
| 4-11 | stairs (`stairs_up`, inverted pyramid) | 40% | 1638 |
| 12-19 | ramp (`ramp_up`, inverted pyramid slope) | 40% | 1638 |

- Robots are split evenly over the 20 columns at start-up and **never change column (type)**. The
  curriculum changes only their row.
- **Row -> difficulty:** each tile gets `difficulty = (row + U(0,1)) / 10`, so row r covers difficulty
  r/10 to (r+1)/10 (each tile has a small random jitter inside that band).
  - Stairs: `step height = 0.03 + difficulty x 0.18` m (3 to 21 cm). Step width 0.30 m.
  - Ramps: the **tangent** of the slope is linear in difficulty, from tan 2.9 deg to tan 30 deg.
  - Flat: every row is the same plane.

| Row | Stairs step height (cm) | Ramp slope (deg) |
|---|---|---|
| 0 | 3.0-4.8 | 2.9-5.9 |
| 1 | 4.8-6.6 | 5.9-8.9 |
| 2 | 6.6-8.4 | 8.9-11.8 |
| 3 | 8.4-10.2 | 11.8-14.6 |
| 4 | 10.2-12.0 | 14.6-17.4 |
| 5 | 12.0-13.8 | 17.4-20.1 |
| 6 | 13.8-15.6 | 20.1-22.8 |
| 7 | 15.6-17.4 | 22.8-25.3 |
| 8 | 17.4-19.2 | 25.3-27.7 |
| 9 | 19.2-21.0 | 27.7-30.0 |

### Pits: robots climb out

Both stairs and ramps are **inverted** pyramids: the robot spawns at the bottom, in the middle, and must
walk uphill to leave the tile.

- **Stairs:** 6 steps (computed by Isaac Lab from the 8 m tile, 1 m tile border, 0.3 m treads), so
  there are **7 rises** from the centre platform to the tile border (6 step edges plus the border). The
  pit is 7 x step height deep (0.21 m on row 0 up to 1.47 m at 21 cm). The centre platform is
  **2.4 m** wide, not the configured `platform_width=3.0`, because the step count is rounded down.
- **Ramps:** the slope starts about 1.75 m from the centre along the tile's axes, and the pit is about
  2.25 m x tan(slope) deep (0.11 m on row 0 up to 1.30 m at 30 deg).

### Eval levels -> training rows

Position on the row axis where each [terrain_spec.md](11_terrain_spec.md) level falls (row r covers r to
r+1). Computed from the formulas above.

| Eval level | Stairs | Row position | Ramp | Row position |
|---|---|---|---|---|
| L0 | 3 cm | 0.0 | 2.9 deg | 0.0 |
| L1 | 6 cm | 1.7 | 4.8 deg | 0.6 |
| L2 | 9 cm | 3.3 | 10 deg | 2.4 |
| L3 | 12 cm | 5.0 | 15 deg | 4.1 |
| L4 | 15 cm | 6.7 | 20 deg | 5.9 |
| L5 | 18 cm | 8.3 | 25 deg | 7.9 |
| L6 | 21 cm | 10.0 (top of row 9) | 30 deg | 10.0 (top of row 9) |

Caveat: the eval spec puts robots 0.5 m inside the patch edge facing a straight climb, while training
robots climb out of a pit. The eval stair shape is still open ([08](08_decisions_and_open_questions.md)).

## Robot and timing

| Item | Value | Where |
|---|---|---|
| Robot | Unitree G1 29-dof, USD `G1/29dof/usd/g1_29dof_rev_1_0/g1_29dof_rev_1_0.usd` under `UNITREE_MODEL_DIR` | `assets/unitree.py` |
| Spawn height | 0.8 m, default joint pose (knees 0.3 rad, etc.) | `assets/unitree.py` |
| Soft joint limits | 90% of the joint range (`soft_joint_pos_limit_factor = 0.9`) | `assets/unitree.py` |
| Robots in parallel | 4096 | `RobotEnvCfg.scene` |
| Physics step | 0.005 s (200 Hz) | `sim.dt` |
| Decimation | 4 physics steps per policy step | `decimation` |
| Policy rate | 0.02 s per step (50 Hz) | dt x decimation |
| Episode length | 20 s = 1000 policy steps | `episode_length_s` |

## Observations

Two groups: **policy** (what the actor sees, with noise) and **critic** (what the critic sees, no noise).

| Term | Size | History | Noise (policy only) | Scale | Policy | Critic |
|---|---|---|---|---|---|---|
| `base_lin_vel` | 3 | 5 | - | 1 | no | yes |
| `base_ang_vel` | 3 | 5 | +-0.2 | 0.2 | yes | yes |
| `projected_gravity` | 3 | 5 | +-0.05 | 1 | yes | yes |
| `velocity_commands` | 3 | 5 | - | 1 | yes | yes |
| `joint_pos_rel` | 29 | 5 | +-0.01 | 1 | yes | yes |
| `joint_vel_rel` | 29 | 5 | +-1.5 | 0.05 | yes | yes |
| `last_action` | 29 | 5 | - | 1 | yes | yes |
| `height_scan` (v1 only) | 187 | 1 | +-0.1 | clip to [-1, 1] | yes | yes |

- **Totals, v1:** policy 96 x 5 + 187 = **667**; critic 99 x 5 + 187 = **682**.
- **Totals, v0:** policy 96 x 5 = **480**; critic 99 x 5 = **495** (no height scan: the v0 policy was blind).
- Height scan: a 17 x 11 grid of rays (1.6 m x 1.0 m, 0.1 m spacing), cast down from 20 m above the
  torso and turned with the robot's heading. Each value is sensor height - ground height - 0.5 m.
- Noise is uniform and added. History 5 means the last 5 steps are stacked, a short memory.
- **Why the critic gets `base_lin_vel`:** this is an *asymmetric actor-critic*. The critic is only used
  in training, so it can use simulator facts that a real robot cannot measure well (body linear
  velocity), which makes its value estimate better. The actor must work from onboard-like sensors only.
  (Rudin's policy *does* observe base linear velocity; ours does not.)

## Actions

29 joint position targets: `target = default pose + 0.25 x action` (`JointPositionActionCfg`,
`scale=0.25`, `use_default_offset=True`). The rsl_rl wrapper clips actions to +-10 (`clip_actions`), so
targets stay within +-2.5 rad of the default pose. Joint PD gains are in `assets/unitree.py`.

## Commands and the speed curriculum

Each robot gets a velocity command `(vx, vy, yaw rate)`, resampled every 10 s (two commands per episode).
2% of robots get a zero command (stand still). `heading_command=False`, so the yaw rate is sampled
directly.

| | Start range (`ranges`) | Ceiling (`limit_ranges`) |
|---|---|---|
| vx (m/s) | -0.1 to 0.1 | -0.5 to 1.0 |
| vy (m/s) | -0.1 to 0.1 | -0.3 to 0.3 |
| yaw rate (rad/s) | -0.2 to 0.2 | -0.2 to 0.2 (already at the ceiling) |

`ranges` is what is actually sampled; `limit_ranges` is only the ceiling the curriculum may grow to.

**Speed curriculum** (`lin_vel_cmd_levels` in `tasks/mdp/curriculums.py`, unchanged from Unitree):

- Checked once every 1000 environment steps (one episode length), which is about every 42 iterations.
- It looks at the robots resetting at that moment and computes their `track_lin_vel_xy` episode sum
  divided by 20 s. If that is **> 0.8 x the term's weight (1.0)**, i.e. they tracked well about 80% of the
  time, then vx and vy ranges each widen by 0.1 m/s on both sides, clipped to the ceiling.
- So vx reaches its 1.0 m/s ceiling after 9 successful checks. Logged as `Curriculum/lin_vel_cmd_levels`
  (current max vx). In Baseline-v1 seed 0 it hit 1.0 at iteration ~4,300.
- Yaw rate is not on a curriculum (it starts at its ceiling).

## Terrain curriculum

v1 uses `terrain_levels_vel_logged` (`tasks/mdp/curriculums.py`). The promotion/demotion logic is copied
from Isaac Lab's `terrain_levels_vel`; the only addition is the "has the episode run?" mask and logging.
Runs at every reset, for the robots being reset:

1. `distance` = horizontal distance from the robot to its tile centre (env origin) at episode end.
2. **Promote** (row + 1) if `distance > 4 m` (half the tile size): the robot walked out of its tile.
3. **Demote** (row - 1) if `distance < 0.5 x |command| x 20 s`, i.e. it covered less than half of what its
   (last) command asked for, and it was not promoted. Minimum row is 0.
4. **After the top:** a robot promoted past row 9 is sent to a **random row 0-9**, so it keeps practising
   everything (same as the paper).
5. The robot respawns at the centre of a tile in its new row (same column), with a random offset (below).

Note that Baseline never looks at falls or safety: a robot that falls after walking 4.1 m is still promoted.

**v1 initial-reset fix.** When the environment is created, every robot is reset once while still sitting
at its creation-time grid position, far from its tile centre. In v0 the curriculum measured that bogus
distance and promoted or demoted robots before they had walked at all, so "everyone starts on row 0"
(`max_init_terrain_level = 0`) was not exactly true. v1 skips robots whose episode has not run yet
(`episode_length_buf == 0`), so all robots really start on row 0.

## Terminations

| Term | Rule | Counts as a fall? |
|---|---|---|
| `time_out` | 20 s reached | no (success) |
| `base_height` | root less than 0.2 m above the terrain under the robot (mean of height-scan hits) | yes |
| `bad_orientation` | body tilted more than 0.8 rad (about 46 deg) from upright | yes |

There is **no base or torso contact termination**, unlike the paper, where a base contact ends the
episode. In our task, torso, pelvis, knee or hand contacts are only penalised (`undesired_contacts`)
and counted (`ep_contact_steps`).

## Events (domain randomization and resets)

| Event | When | What |
|---|---|---|
| `physics_material` | start-up, once per robot | body static and dynamic friction U(0.3, 1.0), 64 buckets, restitution 0. Ground friction is 1.0 with "multiply" combine, so effective friction is 0.3-1.0 |
| `add_base_mass` | start-up | add U(-1, +3) kg to `torso_link` |
| `base_external_force_torque` | reset | force and torque range 0, so it does nothing |
| `reset_base` | reset | x, y offset U(-0.5, 0.5) m from the tile centre, yaw U(-3.14, 3.14), zero velocity |
| `reset_robot_joints` | reset | joints at exactly the default pose (scale 1.0). The velocity "range" multiplies a zero default velocity, so joints start still |
| `push_robot` | every 5 s | **add** a random U(-0.5, 0.5) m/s to the body's x and y velocity |

Start-up randomization is drawn once per robot for the whole run (it does not change at reset).

## Other configs registered for v1

| Entry point | Class | Use |
|---|---|---|
| `env_cfg_entry_point` | `RobotEnvV1Cfg` | training |
| `play_env_cfg_entry_point` | `RobotPlayEnvV1Cfg` | `play.py` default: 32 robots, **small 2 x 10 grid** (rows do not match training rows), full command ranges |
| `play_pinned_env_cfg_entry_point` | `RobotPlayPinnedEnvV1Cfg` | `play.py --terrain_type` and `row_sweep.py`: full 10 x 20 grid, robots pinned to one type and row, constant forward command (0.5 m/s default), curriculum off, no pushes, camera follows robot 0 |
