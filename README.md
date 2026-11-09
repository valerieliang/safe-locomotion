# safe-locomotion

Safety-gated terrain curriculum for legged locomotion: robots are promoted to harder terrain only
when they walk **far and safely**. Base paper: Rudin et al., *Learning to Walk in Minutes Using
Massively Parallel Deep RL* (CoRL 2021). Robot: Unitree G1 (29-dof) in Isaac Lab.

## Layout

```
source/safe_locomotion/safe_locomotion/
  assets/unitree.py            G1 robot config (from unitree_rl_lab)
  tasks/__init__.py            task registration (one task id per variant)
  tasks/g1/velocity_env_cfg.py the B0 task: scene, terrain, commands, obs, rewards, curriculum
  tasks/g1/rsl_rl_ppo_cfg.py   PPO settings (shared by all variants)
  tasks/mdp/                   reward / observation / command / curriculum functions (from unitree_rl_lab)
scripts/rsl_rl/train.py        train a task
scripts/rsl_rl/play.py         watch / record a trained policy, export policy.pt + .onnx
scripts/log_run.py             append a finished run to runs/runs.csv
scripts/compare_env_yaml.py    prove two runs used identical settings
runs/runs.csv                  experiment record (checkpoints are NOT in git)
patches/                       the original B0 edit as a patch on unitree_rl_lab
```

## Tested setup

| Component | Version |
|---|---|
| OS | Windows 10/11 (native; WSL2 cannot render Isaac Sim) |
| GPU driver | NVIDIA **580.88**. 595.xx and newer crash the Isaac Sim 5.1 renderer on RTX 50-series |
| Isaac Sim | 5.1.0 (pip) |
| Isaac Lab | v2.3.0 |
| Python / torch | 3.11 / 2.7.0+cu128 |
| Fixes needed | `setuptools<80` + `flatdict==4.0.1 --no-build-isolation` before installing Isaac Lab; `tensordict==0.8.*`; `h5py==3.11.0` |

## One-time setup (after Isaac Sim + Isaac Lab are installed in `D:\rl\.venv`)

```powershell
D:\rl\.venv\Scripts\Activate.ps1
cd D:\rl\safe-locomotion
uv pip install -e source\safe_locomotion

# robot model: G1 USD files only
cd D:\rl
git lfs install
git clone --filter=blob:none --no-checkout https://huggingface.co/datasets/unitreerobotics/unitree_model
cd unitree_model; git sparse-checkout set G1/29dof; git checkout
setx UNITREE_MODEL_DIR "D:/rl/unitree_model"     # open a new terminal afterwards
```

## Train / watch

Run from the repo root (logs go to `logs\rsl_rl\<task>\`, which is gitignored):

```powershell
python scripts\rsl_rl\train.py --headless --task SafeLoco-G1-B0-v0 --seed 0 --run_name b0_seed0
python scripts\rsl_rl\play.py --task SafeLoco-G1-B0-v0 --num_envs 16
python scripts\rsl_rl\play.py --task SafeLoco-G1-B0-v0 --num_envs 16 --headless --video --video_length 500
```

All runs use `max_iterations = 10000` (set in `rsl_rl_ppo_cfg.py`). Training seeds 0, 1, 2, ...;
seed `1234567` is reserved for the held-out eval terrain.

After every finished run, **before changing any code**:

```powershell
python scripts\log_run.py --variant B0 --run_dir logs\rsl_rl\safeloco_g1_b0_v0\<run folder>
```

## Adding a variant

Add a new env config class (subclass `RobotEnvCfg`) that changes **only** the variant's piece
(B1: reward weights; S1-S3: the `terrain_levels` curriculum function), register a new task id in
`tasks/__init__.py`, then check with `compare_env_yaml.py` that the only differences from B0 are the
intended ones.

## Credits

Task, robot, and MDP code adapted from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
(Apache-2.0), built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause).
See `THIRD_PARTY_NOTICES.md`.
