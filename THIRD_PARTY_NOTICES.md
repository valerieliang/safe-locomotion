# Third-party notices

## unitree_rl_lab

- Source: https://github.com/unitreerobotics/unitree_rl_lab, commit `4960b84`
- License: Apache License 2.0. Full text in `licenses/unitree_rl_lab_LICENSE`.
- Files derived from it:
  - `source/safe_locomotion/safe_locomotion/assets/unitree.py`: G1 config only; model dir read from an env var
  - `source/safe_locomotion/safe_locomotion/tasks/g1/velocity_env_cfg.py`: modified for B0 (see file header)
  - `source/safe_locomotion/safe_locomotion/tasks/g1/rsl_rl_ppo_cfg.py`: modified for B0 (see file header)
  - `source/safe_locomotion/safe_locomotion/tasks/mdp/**`: unchanged
  - `source/safe_locomotion/safe_locomotion/parse_cfg.py`: unchanged
  - `scripts/rsl_rl/train.py`, `play.py`, `cli_args.py`: task registration changed

## Isaac Lab

- Source: https://github.com/isaac-sim/IsaacLab (v2.3.0), BSD-3-Clause.
- The training scripts above originate from Isaac Lab's RSL-RL workflow scripts.
