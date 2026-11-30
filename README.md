# safe-locomotion

Safety-gated terrain curriculum for legged locomotion: robots are promoted to harder terrain only
when they walk **far and safely**. Base paper: Rudin et al., *Learning to Walk in Minutes Using
Massively Parallel Deep RL* (CoRL 2021). Robot: Unitree G1 (29-dof) in Isaac Lab.

## Headline results

Question: Rudin et al. promote a robot to harder terrain when it walks far enough. Does *also* requiring it to walk
**safely** (few joint-limit hits, no non-foot contacts, no falls) give a policy that is as capable but safer, and how does
that compare with just penalising unsafe behaviour harder in the reward?

**Short answer: the reward penalty (B1) made the policy much safer at a capability cost; the safety gates (S1-S3) did not
make it safer, and the strictest gate (S3) made it worse. One seed per variant, so treat all differences as preliminary.**

Final checkpoint, `row_sweep.py` (50 robots per terrain type and row, one 20 s episode at 0.5 m/s, rows 0-9 averaged):


| Variant                       | Stairs: distance (m) | joint-limit steps / m | contact steps / m | fall rate | Ramp: distance (m) | joint-limit steps / m | fall rate |
| ------------------------------- | ---------------------- | ----------------------- | ------------------- | ----------- | -------------------- | ----------------------- | ----------- |
| B0 (baseline)                 | 7.44                 | 2.51                  | 0.195             | 0.0 %     | 7.51               | 4.82                  | 0.6 %     |
| B1 (x10 reward penalties)     | 5.38                 | **0.49**              | **0.019**         | 0.8 %     | 6.22               | **0.77**              | 0.4 %     |
| S1 (hard gate)                | 7.49                 | 6.88                  | 0.279             | 0.8 %     | 7.67               | 8.79                  | 1.8 %     |
| S2 (soft score)               | 7.19                 | 6.73                  | 0.309             | 3.6 %     | 7.66               | 7.03                  | 4.2 %     |
| S3 (gate tightens with level) | 7.07                 | 12.13                 | 0.321             | 9.6 %     | 7.57               | 12.40                 | 5.2 %     |

Mean terrain level reached in training (last 100 iterations), stairs / ramp / flat:
B0 4.78 / 4.56 / 5.45, B1 2.91 / 3.81 / 5.30, S1 3.13 / 4.42 / 5.44, S2 3.53 / 5.18 / 5.91, S3 2.45 / 4.17 / 5.47.

What the numbers say:

- **B1 vs B0:** ~5x fewer joint-limit steps per metre on stairs, ~6x on ramps, ~10x fewer contact steps on stairs. Cost: 28 % less
  stairs distance (5.4 vs 7.4 m) and a lower final stairs level (2.9 vs 4.8).
- **S1-S3 vs B0:** the same distance walked (stairs 7.1-7.5 m vs 7.4 m) but **more** joint-limit steps per metre
  (stairs 6.9 / 6.7 / 12.1 vs 2.5), also on easy rows. Falls are higher too, mostly on the hardest rows.
- **The gates were active**, not dormant: from ~4k iterations on, 56-59 % of resetting robots were far enough for B0's rule and
  18-22 % of them were refused by the gate (about a third of would-be promotions). They slowed the curriculum (lower
  stairs level for S1/S3) without making the policy safer.
- **Training-time tracking and survival were the same for all five** (tracking reward 0.83-0.85, episode length ~997/1000).
- **Per terrain type, progress differs a lot:** flat levels plateau by ~6k iterations while stairs and ramp
  are still rising at 15k (B0 run notes). That motivates an adaptive terrain-allocation extension (re-assigning environments to terrain types by unmet competence), which is **not implemented**.

Why gating may not help (hypotheses, not tested): the gate changes only *which terrain a robot is sent to*, never the reward,
so the policy gets no gradient against joint-limit use; and B0's reward already penalises joint limits (-5) and contacts (-1), so a
distance-only B0 is already fairly safe. A 5 % joint-limit threshold sits near B0's own average (~40 steps of 1000), so the gate
only trims the tail.

### Caveats

- One training seed per variant: no confidence intervals. S2 was resumed once after a crash at iteration 5,300 (curriculum state restored).
  S1 was trained on a teammate's GPU (same commit and settings, not bit-identical simulation).
- The sweep is a **proxy**: training terrain, constant 0.5 m/s command, fallen robots included in per-metre rates. The held-out
  evaluation in `terrain_spec.md` (seed 1234567, friction grid, velocity-tracking error) has **not** been run.
- **Unexplained:** on ramp row 0 (the easiest) every gated variant has falls and no other variant does: survival S1 92 %, S2 80 %, S3 58 %,
  vs 100 % for B0/B1. It is systematic. Look at a video before claiming anything about it.
- Thresholds (5 % joint-limit, 0.5 % contact, S2 score 0.75, S3 tightening 0.6, B1 x10) are first guesses informed by B0 logs, not tuned.

Full tables, plots, per-row sweeps and the run list are in [results/](results/README.md) (rebuild with `scripts/build_results.py`).

## Contributions

1. **Isaac Lab port of Rudin-style massively parallel PPO with a terrain curriculum, on a 29-dof humanoid** (G1) instead of a quadruped,
   using the paper's deployed setting (4096 envs x 24 steps, 5 epochs, 4 mini-batches, gamma 0.99, lambda 0.95) and a perceptive
   policy (187-ray height scan) on flat / stairs (3-21 cm) / ramps (2.9-30 deg) with 10 difficulty rows.
2. **Safety instrumentation that provably does not change learning:** per-episode joint-limit, contact, fall and distance counters,
   registered as a zero-valued reward term. A 2-iteration run with and without them gives bit-identical losses, rewards and episode lengths.
3. **Three safety-gated promotion rules** (S1 hard gate, S2 soft score, S3 level-dependent gate) and a **reward-penalty control (B1)** that separates
   "safer curriculum" from "safer reward". Each variant differs from B0 by one setting, verified with `compare_env_yaml.py`.
4. **Gate diagnostics** (`frac_far`, `frac_blocked`) showing how often each gate overrode B0's promotion decision.
5. **Reproducibility tooling:** curriculum state saved and restored with every checkpoint (used to resume S2), run records with the code commit
   in `runs/runs.csv`, and a held-out evaluation spec (`terrain_spec.md`).
6. **An empirical negative result**: promotion gating alone did not improve safety here, whereas increasing reward penalties did.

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


| Component      | Version                                                                                                                   |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------- |
| OS             | Windows 10/11 (native; WSL2 cannot render Isaac Sim)                                                                      |
| GPU driver     | NVIDIA **580.88**. 595.xx and newer crash the Isaac Sim 5.1 renderer on RTX 50-series                                     |
| Isaac Sim      | 5.1.0 (pip)                                                                                                               |
| Isaac Lab      | v2.3.0                                                                                                                    |
| Python / torch | 3.11 / 2.7.0+cu128                                                                                                        |
| Fixes needed   | `setuptools<80` + `flatdict==4.0.1 --no-build-isolation` before installing Isaac Lab; `tensordict==0.8.*`; `h5py==3.11.0` |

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

## Variants (B1, S1, S2, S3) — task ids `SafeLoco-G1-<variant>-v1`

All are B0-v1 plus one change; all five have been trained (seed 0). Values below are the ones **used for the reported results**
(checked with `compare_env_yaml.py` against B0; they match `velocity_env_cfg.py` on `main`).


| Task | Only difference from B0-v1                                                                                                                                                                 |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `B1` | reward weights `dof_pos_limits` -5 -> **-50**, `undesired_contacts` -1 -> **-10** (`RewardsB1Cfg`, x10)                                                                                    |
| `S1` | `terrain_levels` = `terrain_levels_safety_gated(mode="S1")`: promote iff walked > half a tile AND not fell AND joint-limit step fraction <= **5 %** AND contact step fraction <= **0.5 %** |
| `S2` | soft score `0.5*dist + 0.5*safety >= 0.75` (dist = distance / half tile clipped to 1; safety = 0 if fell else 1 - clip(0.5*jl/5% + 0.5*con/0.5%))                                          |
| `S3` | S1 with thresholds shrinking linearly with level, to 40 % of the base value at the top row (`tighten=0.6`): 5 % / 0.5 % at row 0 to 2 % / 0.2 % at row 9                                   |

Demotion is identical to B0 in all of them. Extra curriculum logs: `Curriculum/terrain_levels/frac_far` (B0 would promote) and
`frac_blocked` (far enough but refused by the safety rule), the stall diagnostic from the plan's risk table.
**All thresholds (5 %, 0.5 %, 0.75, 0.6, B1 weights) are first guesses** calibrated roughly on B0-v1's `ep_joint_*_steps` /
`ep_contact_steps` logs (B0 averaged ~40-58 joint-limit and ~1-2 contact steps per 1000-step stairs episode); they were not tuned.
Safety fractions use steps / episode_steps from `SafetyCounters`, matching `terrain_spec.md` section 7 definitions.

**To run everything, follow [RUNBOOK.md](RUNBOOK.md)** (smoke test, thresholds, training, analysis, videos).
`scripts/run_variant.ps1` trains + logs + sweeps one variant/seed; `scripts/aggregate_sweeps.py` and `scripts/plot_training.py` make the report plots.

## Adding a variant

Add a new env config class (subclass `RobotEnvCfg`) that changes **only** the variant's piece
(B1: reward weights; S1-S3: the `terrain_levels` curriculum function), register a new task id in
`tasks/__init__.py`, then check with `compare_env_yaml.py` that the only differences from B0 are the
intended ones.

## Credits

Task, robot, and MDP code adapted from [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab)
(Apache-2.0), built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (BSD-3-Clause).
See `THIRD_PARTY_NOTICES.md`.
