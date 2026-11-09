# Reading the RSL-RL Training Log

## Performance
| Field | Meaning |
|---|---|
| `steps/s` | Env steps simulated per second (throughput across all parallel envs). |
| `collection` / `learning` | Seconds spent rolling out the policy vs. doing the PPO update. |

## PPO / Policy stats
| Field | Meaning |
|---|---|
| `Mean action noise std` | Std-dev of the Gaussian action distribution. Higher = more exploration. Should slowly decrease as the policy gets confident. |
| `Mean value_function loss` | Critic's error predicting returns. Lower = better value estimates. |
| `Mean surrogate loss` | PPO clipped policy objective. Hovers near 0; sign/size alone isn't very informative. |
| `Mean entropy loss` | Policy entropy (exploration). Falls over training as std shrinks. |
| `Mean reward` | Average total episode reward. Here it is negative (-5.99) because penalties (incl. the -200 termination penalty) outweigh positives. |
| `Mean episode length` | Avg steps before an episode ends. 77 steps (~1.5 s at 50 Hz) is very short: robots are falling quickly. |

## Episode_Reward/* (per-term, already weighted, averaged per step)
**Positive (want these to grow):**
- `track_lin_vel_xy` – follows commanded forward/side velocity.
- `track_ang_vel_z` – follows commanded yaw rate.
- `alive` – small bonus per step for not terminating.
- `gait` – rewards a proper alternating-foot gait.
- `feet_clearance` – rewards lifting feet during swing.

**Negative (penalties; want these closer to 0):**
- `termination_penalty` – the -200 on falling. **-0.2 here means essentially every episode ends in a fall.**
- `base_linear_velocity` / `base_angular_velocity` – penalize unwanted body motion (z velocity, roll/pitch rates).
- `joint_vel`, `joint_acc` – penalize jerky joint motion.
- `action_rate` – penalizes change in actions between steps (smoothness). Currently the largest penalty.
- `dof_pos_limits` – penalizes approaching joint limits.
- `energy` – penalizes power/torque use.
- `joint_deviation_arms/waists/legs` – penalize drifting from the default pose.
- `flat_orientation_l2` – penalizes tilted torso.
- `base_height` – penalizes deviating from target height.
- `feet_slide` – penalizes feet sliding while in contact.
- `undesired_contacts` – penalizes non-foot body parts touching the ground.

## Curriculum
| Field | Meaning |
|---|---|
| `terrain_levels` | Avg terrain difficulty level (0 = flat / not advancing). |
| `lin_vel_cmd_levels` | Current speed-command range scale (0.1 = commands within ±0.1 m/s). Grows as the robot tracks well. |

## Metrics
| Field | Meaning |
|---|---|
| `error_vel_xy` | Linear velocity tracking error (m/s). Lower is better. |
| `error_vel_yaw` | Yaw rate tracking error (rad/s). Lower is better. |

## Episode_Termination/* (fraction of ended episodes by cause)
| Field | Meaning |
|---|---|
| `time_out` | Reached max episode length (success). |
| `base_height` | Torso dropped below the height threshold. |
| `bad_orientation` | Torso tilted too far (fell over). |

## What this snapshot says
- **Early training**: 100% of episodes end by `bad_orientation`, 0% time out, episodes last ~77 steps. The robot is still falling.
- Velocity tracking rewards are small and the termination penalty dominates, so mean reward is negative.
- Action noise std of 0.65 is still high; expect it to drop as learning progresses.
- Healthy signs to watch for later: episode length rising, `time_out` fraction rising, `bad_orientation` falling, tracking rewards increasing, `termination_penalty` going toward 0.
