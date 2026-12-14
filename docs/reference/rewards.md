# 03. Rewards and penalties

Source of truth: `RewardsCfg` and `RewardsV1Cfg` in `tasks/g1/velocity_env_cfg.py`. Function code is in
Isaac Lab (`isaaclab/envs/mdp/rewards.py`, `isaaclab_tasks/.../locomotion/velocity/mdp/rewards.py`),
`tasks/mdp/rewards.py` (Unitree) and `tasks/mdp/terrain_relative.py` (ours).

Every step, each term adds `weight x value x dt` to the reward (dt = 0.02 s). Positive weight = reward,
negative = penalty.

## All v1 terms

Origin: **unitree** = unchanged from unitree_rl_lab `4960b84`; **unitree, modified** = same term, our
change; **ours** = added by us.

| Term | Function | Weight | In plain words | Origin | Safety-related? |
|---|---|---|---|---|---|
| `track_lin_vel_xy` | `track_lin_vel_xy_yaw_frame_exp` (std = 0.5) | +1.0 | Reward for matching the commanded forward and sideways speed: exp(-error^2 / 0.25) | unitree | |
| `track_ang_vel_z` | `track_ang_vel_z_exp` (std = 0.5) | +0.5 | Reward for matching the commanded turn rate | unitree | |
| `alive` | `is_alive` | +0.15 | Small bonus for every step not ending in a fall | unitree | |
| `termination_penalty` | `is_terminated` | -200 | One-off cost when the episode ends by a fall (not by time-out) | ours | yes (falls) |
| `base_linear_velocity` | `lin_vel_z_l2` | -2.0 | Penalise bouncing: body vertical speed squared | unitree | |
| `base_angular_velocity` | `ang_vel_xy_l2` | -0.05 | Penalise body roll and pitch rates | unitree | |
| `joint_vel` | `joint_vel_l2` | -0.001 | Penalise fast joint motion (sum of squared joint speeds) | unitree | |
| `joint_acc` | `joint_acc_l2` | -2.5e-7 | Penalise jerky joint motion (squared joint accelerations) | unitree | |
| `action_rate` | `action_rate_l2` | -0.05 | Penalise changing the action a lot from one step to the next | unitree | |
| `dof_pos_limits` | `joint_pos_limits` | -5.0 | Penalise joints beyond their soft limits (90% of range), by how far past | unitree | yes (joint limits) |
| `energy` | `energy` | -2e-5 | Penalise mechanical power: sum of abs(joint speed x torque) | unitree | |
| `joint_deviation_arms` | `joint_deviation_l1` | -0.1 | Keep shoulders, elbows, wrists near the default pose | unitree | |
| `joint_deviation_waists` | `joint_deviation_l1` | -1.0 | Keep the waist joints near the default pose | unitree | |
| `joint_deviation_legs` | `joint_deviation_l1` | -1.0 | Keep hip roll and hip yaw near the default pose | unitree | |
| `flat_orientation_l2` | `flat_orientation_l2` | -5.0 | Penalise a tilted body (gravity not straight down in the body frame) | unitree | yes (orientation) |
| `base_height` | `base_height_l2` with height scanner | -10 | Keep the root 0.78 m above the mean terrain height under the robot | unitree, modified (terrain-relative) | yes (crouching / collapsing) |
| `gait` | `feet_gait` (period 0.8 s, offsets 0 / 0.5, stance 55%) | +0.5 | Reward an alternating left/right stepping rhythm; only when command > 0.1 m/s | unitree | |
| `feet_slide` | `feet_slide` | -0.2 | Penalise feet sliding while touching the ground | unitree | mild (slipping) |
| `feet_clearance` | `foot_clearance_reward_terrain` (target 0.1 m) | +1.0 | Reward swinging feet about 10 cm above the mean terrain height under the robot | unitree, modified (terrain-relative) | mild (tripping) |
| `undesired_contacts` | `undesired_contacts` (threshold 1 N) | -1.0 | -1 per body other than the feet (name without "ankle") pushing on anything with > 1 N | unitree | yes (contacts) |
| `safety_counters` | `SafetyCounters` | +1.0 | **Always 0.** Logging hook, not a reward (see below) | ours (v1) | logging only |

Notes:

- "Terrain under the robot" means the mean height of the 187 height-scan hits (a 1.6 m x 1.0 m patch).
  On stairs that patch spans several steps, so `base_height` and `feet_clearance` use an average step
  height, not the exact surface under the foot.
- Contact checks take the largest force over the last 3 physics sub-steps (`history_length=3`).

## Reading `Episode_Reward/*` in TensorBoard

`Episode_Reward/<term>` = mean over robots that just finished an episode of that term's **episode sum**
(already weighted and multiplied by dt), **divided by 20 s**.

- It is "reward per second of a full-length episode". For a robot that survives the whole 20 s,
  `track_lin_vel_xy` = 1.0 means perfect tracking all the time.
- The division is always by 20 s, even for episodes that ended early by a fall.
- **Survival-time effect:** a robot that lives longer collects more of every per-step penalty. Early in
  training, when robots fall after 1-2 s, penalties look small; as survival grows, `action_rate`,
  `joint_vel` and friends grow too. This is not the robot getting worse. Compare penalties only when
  `Train/mean_episode_length` is similar.
- `termination_penalty`: one fall costs 200 x 0.02 = 4 per episode, so the logged value is
  -0.2 x (fraction of episodes ending in a fall). -0.2 means every episode ends in a fall.

## `safety_counters` always returns 0

`SafetyCounters` (`tasks/mdp/safety_counters.py`) is registered as a reward term only because reward
terms run every step and get reset with the episode. That gives a simple per-step hook to count, per
episode: joint position limit steps, joint velocity limit steps, undesired-contact steps, fell, distance
and path length (definitions follow [terrain_spec.md](terrain_spec.md) section 7). The curriculum reads
these counters at episode end; that is how `ep_*` tags are logged, and how HardGate/SoftScore will read safety
(`get_safety_counters(env)`).

- It returns zeros, so the total reward is unchanged. It only reads simulator state and draws no random
  numbers.
- Its weight is 1.0 instead of 0 because Isaac Lab skips terms whose weight is exactly 0, and then the
  counters would never run.
- A 2-iteration run with and without the logging terms gave bit-identical losses, rewards and episode
  lengths (see docs/reference/setup.md).

## Comparison with the paper

Rudin et al. use nine terms (Table 2), each multiplied by dt:

| Paper term | Paper weight | Our closest term | Our weight | Difference |
|---|---|---|---|---|
| Linear velocity tracking, exp(-err^2 / 0.25) | 1 | `track_lin_vel_xy` | 1.0 | same kernel and weight |
| Angular velocity tracking | 0.5 | `track_ang_vel_z` | 0.5 | same |
| Vertical velocity penalty | 4 | `base_linear_velocity` | 2.0 | half as strong |
| Roll/pitch rate penalty | 0.05 | `base_angular_velocity` | 0.05 | same |
| Joint motion (acc^2 + vel^2) | 0.001 | `joint_vel` + `joint_acc` | 0.001 / 2.5e-7 | acceleration term much weaker |
| Joint torques (torque^2) | 0.00002 | `energy` (abs(speed x torque)) | 2e-5 | power instead of torque squared |
| Action rate | 0.25 | `action_rate` | 0.05 | 5x weaker |
| Collisions (knee, shank, foot on vertical surface) | 0.001 (as printed in Table 2) | `undesired_contacts` (every non-ankle body) | 1.0 | more bodies, much heavier |
| Feet air time | 2 | `gait` + `feet_clearance` | 0.5 + 1.0 | different idea: fixed rhythm and swing height |

**Our extra terms:** `alive`, `termination_penalty`, `dof_pos_limits`, the three `joint_deviation_*`,
`flat_orientation_l2`, `base_height`, `feet_slide`, `safety_counters`. (The paper also ends the episode on
base contact; we do not.)

**What this means for the experiment.** Our Baseline already contains several safety-related penalties: joint
limits (-5), undesired contacts (-1), orientation (-5), base height (-10) and falling (-200). The paper's
reward has almost none of these. So Baseline is likely already fairly safe, and the Baseline vs HardGate gap may be
smaller than it would be with Rudin's nine terms. Keep this in mind when interpreting HardGate and when sizing
RewardPenalty's extra penalties.
