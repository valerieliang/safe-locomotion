# Experiments

Five training runs on the Unitree G1 (29-dof, perceptive policy) with the same PPO settings, each differing from the
control by one setting (checked with `scripts/compare_env_yaml.py`). Results: [results.md](results.md).

| Role | Name | Task id | What changes vs the control | Question it answers |
|---|---|---|---|---|
| Control | **Baseline** | `SafeLoco-G1-Baseline-v1` | nothing (Rudin et al. rule) | what the unchanged curriculum gives |
| Curriculum only | **HardGate** | `SafeLoco-G1-HardGate-v1` | promotion also requires safe behaviour (hard AND) | can refusing unsafe promotions change behaviour? |
| Curriculum only | **SoftScore** | `SafeLoco-G1-SoftScore-v1` | promotion uses a weighted distance + safety score | does a graded rule reach further than a hard one? |
| Curriculum only | **Adaptive** | `SafeLoco-G1-Adaptive-v1` | HardGate whose thresholds shrink as level rises | does pushing the lever harder reach further? |
| Reference | **RewardPenalty** | `SafeLoco-G1-RewardPenalty-v1` | reward weights x10: joint-limit -5 to -50, undesired contact -1 to -10 | can these safety measures be moved at all? |

RewardPenalty is **not** a curriculum and not a competitor to the three rules. It calibrates them: it shows how much
the measures move when the policy gets a direct gradient.

`SafeLoco-G1-Baseline-v0` is the earlier environment (no safety counters or per-terrain logging). It stays registered
only so old checkpoints load in `play.py`; it is not part of the comparison.

## Baseline (Rudin-style curriculum)

Each robot is on a terrain row (difficulty level). At episode end:

- **promote** if it walked farther than half a terrain tile (`far`),
- **demote** if it walked less than half the distance its command asked for,
- otherwise stay.

Reward is Isaac Lab's G1 velocity reward: tracking, plus a joint-limit penalty (-5), an undesired-contact penalty (-1) and a
termination penalty (-200) for falling.

## RewardPenalty (reference)

Same curriculum as Baseline. Only the two safety penalty weights are multiplied by 10. Safety is pushed through the reward, so
the policy gets a gradient against unsafe behaviour. The gates below change only *where the robot is sent*, never the reward.

## The curriculum-only rules (HardGate, SoftScore, Adaptive)

All three use the `terrain_levels_safety_gated` curriculum term and share the per-episode safety measures:

- `jl`: fraction of episode steps with a joint at its limit
- `con`: fraction of episode steps with a non-foot contact
- `fell`: whether the robot fell
- thresholds (`SAFETY_GATE_THRESHOLDS`): `jl` at most **5 %**, `con` at most **0.5 %**. These are first guesses from Baseline logs, not tuned.

Demotion is identical to Baseline in all three; only promotion changes.

### HardGate
Promote only if `far` **and** not fell **and** `jl <= 5 %` **and** `con <= 0.5 %`.

### SoftScore
`score = alpha * distance + (1 - alpha) * safety`, with `alpha = 0.5`, where `distance` is distance over half a tile (capped at 1) and
`safety = 0` if fell, else `1 - clip(0.5*jl/5% + 0.5*con/0.5%, 0, 1)`. Promote if `score >= 0.75`. A perfectly safe robot needs
50 % of the Baseline distance. An unsafe one is never promoted, since its score is at most `alpha` = 0.5. With a full-distance walk the
threshold equals roughly HardGate's joint-limit strictness, so HardGate vs SoftScore isolates hard vs soft.

### Adaptive
HardGate, but both thresholds are multiplied by `1 - 0.6 * level / (num_rows - 1)`: full strength on row 0, 40 % at the top row.
Harder terrain demands safer walking.

## Measuring "safe"

Safety counters (`jl`, `con`, falls, distance) are logged per episode by a zero-weight reward term, so they do not change
learning. Gate diagnostics, logged for the gate variants:

- `frac_far`: share of resetting robots that Baseline would have promoted
- `frac_blocked`: share of resetting robots that were far enough but refused by the gate

Evaluation (`scripts/row_sweep.py`): 50 robots per terrain type and row, one 20 s episode at 0.5 m/s, rows 0-9 averaged. Metrics:
distance (m), joint-limit steps per metre, contact steps per metre, fall rate. Terrain types: flat, stairs (3-21 cm), ramps (2.9-30 deg).
This is a proxy on training terrain; the held-out evaluation is specified in [terrain_spec.md](../reference/terrain_spec.md).

## Adding a variant

Change only one piece relative to Baseline-v1, add a config class in `velocity_env_cfg.py` named `RobotEnv<Name>Cfg`, add the name to
the registration loop in `tasks/__init__.py` and to `run_variant.ps1` / `scripts/analysis/aggregate_sweeps.py`, then verify with `compare_env_yaml.py`.
Run it with `scripts\run_variant.ps1 -Variant <Name> -Seed 0`.

## Naming history

Earlier commits, logs and `runs/runs.csv` use the old labels: B0 = Baseline, B1 = RewardPenalty, S1 = HardGate, S2 = SoftScore,
S3 = Adaptive. Existing run folders on disk keep names like `safeloco_g1_s1_v1/…`.
