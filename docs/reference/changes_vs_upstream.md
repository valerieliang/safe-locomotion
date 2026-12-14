# 07. Changes vs. upstream unitree_rl_lab

Upstream: [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab), commit `4960b84`, G1
29-dof velocity task. Files derived from it are listed in
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). Everything below was checked by diffing our files
against the upstream files at that commit.

## v0 changes (`SafeLoco-G1-Baseline-v0`)

### `tasks/g1/velocity_env_cfg.py`

| Change | Upstream | Ours | Why | Motivated by |
|---|---|---|---|---|
| Training terrain | `COBBLESTONE_ROAD_CFG`: flat plane only (9 x 21) | `G1_STAIRS_RAMP_CFG`: 10 x 20, flat 20% / ascending stairs 3-21 cm 40% / ascending ramps 2.9-30 deg 40% | Upstream has nothing to climb, so the terrain curriculum does nothing. Ranges match the eval spec | Project design |
| Start row | `max_init_terrain_level = num_rows - 1` (random row) | `0` | Curriculum starts everyone on the easiest row, as in the paper | Project design |
| Initial yaw-rate range | +-0.1 rad/s | +-0.2 rad/s (= the ceiling) | Yaw rate has no curriculum, so upstream would stay at +-0.1 forever, below the eval command C4 (0.2 rad/s) | Not recorded (in place since run 3) |
| Speed curriculum | On (start vx, vy +-0.1) | On, same start (it was switched off for runs 3-4, then back on) | Learn slowly first; full speed from the start led to standing in place | Runs 3 and 4 |
| `termination_penalty` | none | `is_terminated`, weight -200 | Without it, falling cost nothing and robots fell after ~4.7 s | Run 3 |
| `base_height` reward | world z, target 0.78 | Same target, measured above the mean terrain under the robot (height scanner) | World z is wrong in pits | Height bug |
| `feet_clearance` reward | `foot_clearance_reward` (world z) | `foot_clearance_reward_terrain` | Same | Height bug |
| `base_height` termination | `root_height_below_minimum` (world z) | `root_height_below_minimum_terrain` | Robots on deep pit rows were "fallen" at spawn | Height bug |
| Imports | `unitree_rl_lab...` | `safe_locomotion...` | Port | Repo move |

### `tasks/g1/rsl_rl_ppo_cfg.py`

| Change | Upstream | Ours | Why | Motivated by |
|---|---|---|---|---|
| `max_iterations` | 50000 | 10000 (v0), 15000 (v1) | Fits the GPU budget; same for every variant | Budget |
| `clip_actions` | not set | 10.0 | Run 1 diverged | Run 1 |
| `noise_std_type` | scalar (default) | "log" | Keeps the exploration noise positive and stable | Run 1 |

### New files (ours)

- `tasks/mdp/terrain_relative.py`: `ground_height`, `root_height_below_minimum_terrain`,
  `foot_clearance_reward_terrain`. On flat ground they give the same result as the world-z versions.
- `tasks/mdp/__init__.py`: one added import for it (more added in v1, below).

### Unchanged

Rewards other than the three above, observations, actions, events, commands' limits, terminations other
than `base_height`, the robot config (only the model path is read from `UNITREE_MODEL_DIR`), and the
`lin_vel_cmd_levels` curriculum function. `train.py` / `play.py` only register our tasks and drop the
deploy-config export.

## v1 changes (`SafeLoco-G1-Baseline-v1`)

v1 is defined as subclasses at the bottom of `velocity_env_cfg.py`; the v0 classes above them are frozen
so old checkpoints still load.

| Change | Where | Why |
|---|---|---|
| 187-ray height scan in policy and critic (history 1; proprioception keeps history 5) | `ObservationsV1Cfg` | The paper's policy is perceptive; the blind policy stalled around 7-8 cm stairs |
| `terrain_levels_vel_logged`: same promotion logic as Isaac Lab, plus per-type and safety logging | `CurriculumV1Cfg`, `mdp/curriculums.py` | Needed to see stairs vs ramp vs flat, and for HardGate |
| Skip promotion/demotion for robots whose episode has not run yet | `mdp/curriculums.py` | Robots really start on row 0 |
| `safety_counters` reward term (returns 0) | `RewardsV1Cfg`, `mdp/safety_counters.py` | Per-episode safety counts (spec section 7) for logging and for HardGate/SoftScore |
| Save and restore curriculum state next to each checkpoint | `mdp/curriculum_state.py`, `train.py` | Resumed runs would otherwise restart on row 0 at the slowest speed |
| Pinned play config and `pin_terrain` | `RobotPlayPinnedEnvV1Cfg`, `mdp/pinning.py`, `play.py`, `row_sweep.py` | Videos and capability sweeps at a chosen type and row |
| `train.py` writes `params/git.yaml` and `params/git.diff` | `scripts/rsl_rl/train.py` | Every run records its exact code |
| `max_iterations = 15000` | `BaseV1PPORunnerCfg` | 10k looked short |

Nothing in v1 changes the reward, terrain, commands, events or terminations.

## Historical patch

`patches/unitree_b0_terrain.patch` is a diff against upstream `4960b84` from before the port: the
stairs/ramp terrain, start row 0, full command ranges from the start, the speed curriculum commented out,
`clip_actions` and log std. It has no termination penalty and no terrain-relative heights, so it matches
the **run 3** setup. Do not apply it to reproduce current runs. (an older note called it the run-4
setup, but run 4's saved config already includes the -200 termination penalty.)
