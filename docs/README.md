# safe-locomotion

Safety-gated terrain curriculum for legged locomotion: robots are promoted to harder terrain only
when they walk **far and safely**. Base paper: Rudin et al., *Learning to Walk in Minutes Using
Massively Parallel Deep RL* (CoRL 2021). Robot: Unitree G1 (29-dof) in Isaac Lab.

New to the project? Start with the project documentation in [docs/](docs/README.md).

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
scripts/row_sweep.py            sweep a checkpoint over terrain type x row (v1)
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

v0 runs use `max_iterations = 10000`, v1 runs 15000 (set in `rsl_rl_ppo_cfg.py`). Training seeds 0, 1, 2, ...;
seed `1234567` is reserved for the held-out eval terrain.

After every finished run, **before changing any code**:

```powershell
python scripts\log_run.py --variant B0 --run_dir logs\rsl_rl\safeloco_g1_b0_v0\<run folder>
```

## SafeLoco-G1-B0-v1 (final-experiment environment)

`SafeLoco-G1-B0-v1` is B0-v0 plus the changes below; v0 stays registered so old checkpoints load in `play.py`.
Logs go to `logs/rsl_rl/safeloco_g1_b0_v1/`, `max_iterations = 15000`.

- **Height scan** (Rudin et al.): 187 rays (17 x 11 grid, 1.6 x 1.0 m, torso_link) in both policy and critic groups, `clip (-1, 1)`,
  `Unoise(-0.1, 0.1)` on the policy copy only. History is per term (5 for proprioception, 1 for the scan), so the actor
  input is 96*5 + 187 = 667 and the critic 99*5 + 187 = 682.
- **Logging only (cannot change learning)**:
  - `Curriculum/terrain_levels/<key>`: overall mean level; per type (flat / stairs / ramp) mean and max level, and the
    fraction promoted / demoted among the envs being reset; per-type means of the episode safety counters.
    `terrain_levels_vel_logged` has the same promotion/demotion code as Isaac Lab's `terrain_levels_vel`.
  - `mdp/safety_counters.py`: per-episode counters (joint position / velocity limit steps, undesired-contact steps, fell,
    distance, path length), definitions from `terrain_spec.md` section 7. Registered as a reward term with weight 1.0 that
    returns exactly 0 and only reads state. A later promotion rule reads them with `get_safety_counters(env)`.
  - `curriculum_<iter>.pt` is saved next to every `model_<iter>.pt` (per-env terrain level/type, command ranges,
    step counter) and restored by `train.py --resume`.
  - Check: a 2-iteration run with and without these terms gives bit-identical losses, rewards and episode lengths, and
    `compare_env_yaml.py` shows only the logging differences (`terrain_levels.func`, `rewards.safety_counters`).
    Why: the counters add 0.0 to the reward and only read simulator state (no writes, no random numbers); the curriculum
    function's extra lines run after `update_env_origins` and only read; saving writes a file; restoring runs only on `--resume`.

- **Videos at a chosen terrain**: `python scripts\rsl_rl\play.py --task SafeLoco-G1-B0-v1 --checkpoint <model.pt> --headless --video --video_length 500 --num_envs 8 --terrain_type stairs --terrain_row 8`
  pins all robots to that type/row (constant forward command 0.5 m/s, curriculum off, no pushes, camera follows robot 0).
- **Row sweep** (quick capability check, not the official eval): `python scripts\row_sweep.py --headless --checkpoint <model.pt>`
  runs 50 robots per (type, row) for one 20 s episode at 0.5 m/s, prints a table per type and writes a CSV to `outputs/`.

## Adding a variant

Add a new env config class (subclass `RobotEnvCfg`) that changes **only** the variant's piece
(B1: reward weights; S1-S3: the `terrain_levels` curriculum function), register a new task id in
`tasks/__init__.py`, then check with `compare_env_yaml.py` that the only differences from B0 are the
intended ones.

## Credits

Task, robot, and MDP code adapted from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
(Apache-2.0), built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause).
See `THIRD_PARTY_NOTICES.md`.
