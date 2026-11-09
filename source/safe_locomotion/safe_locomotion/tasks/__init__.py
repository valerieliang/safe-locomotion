"""Register the project's Gym tasks.

Only gymnasium is imported here, so this module is safe to import before the Isaac Sim app starts.
Config modules are loaded lazily from the entry-point strings.

Each variant (B0, B1, S1, S2, S3) gets its own task id. Everything except the variant's own
change must stay identical to B0 so comparisons are fair.
"""

import gymnasium as gym

_G1 = f"{__name__}.g1"

gym.register(
    id="SafeLoco-G1-B0-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{_G1}.velocity_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_G1}.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)
