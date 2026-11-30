"""Register the project's Gym tasks.

Only gymnasium is imported here, so this module is safe to import before the Isaac Sim app starts.
Config modules are loaded lazily from the entry-point strings.

Each variant (Baseline, RewardPenalty, HardGate, SoftScore, Adaptive) gets its own task id. Everything except the variant's own
change must stay identical to Baseline so comparisons are fair.
"""

import gymnasium as gym

_G1 = f"{__name__}.g1"

gym.register(
    id="SafeLoco-G1-Baseline-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_G1}.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# Baseline-v1: final-experiment environment (v0 stays registered so old checkpoints still load in play.py).
gym.register(
    id="SafeLoco-G1-Baseline-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotEnvV1Cfg",
        "play_env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotPlayEnvV1Cfg",
        "play_pinned_env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotPlayPinnedEnvV1Cfg",
        "rsl_rl_cfg_entry_point": f"{_G1}.rsl_rl_ppo_cfg:BaseV1PPORunnerCfg",
    },
)

# RewardPenalty / HardGate / SoftScore / Adaptive: Baseline-v1 plus exactly one change each (RewardPenalty: reward weights; the gate variants: the terrain_levels term).
for _variant in ("RewardPenalty", "HardGate", "SoftScore", "Adaptive"):
    gym.register(
        id=f"SafeLoco-G1-{_variant}-v1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotEnv{_variant}Cfg",
            "play_env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotPlayEnvV1Cfg",
            "play_pinned_env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotPlayPinnedEnvV1Cfg",
            "rsl_rl_cfg_entry_point": f"{_G1}.rsl_rl_ppo_cfg:BaseV1PPORunnerCfg",
        },
    )
