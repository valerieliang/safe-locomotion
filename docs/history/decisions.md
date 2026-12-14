# 08. Decisions and open questions

## Decisions made

| Decision | Reason |
|---|---|
| **Isaac Lab, not legged_gym** | legged_gym runs on Isaac Gym, which is deprecated. Isaac Lab is maintained and Unitree ships a G1 velocity task for it (unitree_rl_lab) |
| **Unitree G1 (29-dof)** | unitree_rl_lab provides a ready G1 29-dof velocity task on Isaac Lab |
| **3 terrain types: flat, stairs, ramp** | Each is controlled by one difficulty number, which keeps the eval grid small. The paper's rough and obstacle terrain are left out |
| **Perceptive policy (v1)** | The paper's policy sees a height scan; the blind v0 policy stalled at roughly 7-8 cm stairs (estimate), far below the eval range |
| **15,000 iterations, the same for every run** | v0 was still rising at 10k. 15k is about 12.5 h per run. Equal length keeps variants comparable |
| **Final checkpoint only** (`model_14999.pt`) | Picking a checkpoint by eval results would leak the test set into training choices |
| **Training seeds 0, 1, 2** | Seed is the unit of replication (spec section 9). Three is the minimum for a confidence interval |
| **Eval seed 1234567 reserved** | The held-out terrain must never be seen in training |
| **Keep Unitree's reward set** (not stripped to Rudin's 9 terms) | Unitree tuned it for the G1; Rudin's nine terms were tuned for a quadruped. Cost: Baseline is already fairly safe ([rewards](../reference/rewards.md)) |

## Resolved since the first draft

RewardPenalty = x10 on `dof_pos_limits` and `undesired_contacts`; HardGate thresholds = 5 % joint-limit steps, 0.5 % contact steps, no fall;
joint velocity limits not gated. Details in [results.md](../study/results.md). Seeds: only seed 0 was run.

## Open questions (the first two rows below are answered above)

| Question | Notes | Owner |
|---|---|---|
| **RewardPenalty: which penalties, and how much bigger?** | Candidates: `dof_pos_limits`, `undesired_contacts`, `flat_orientation_l2`, `termination_penalty`. A single multiplier (e.g. 2x or 5x) is simplest to explain | TBD |
| **HardGate: gate terms and thresholds** | Calibrate from the Baseline `row_sweep.py` results and training logs (e.g. per-episode contact steps, joint-limit steps, no fall). Decide **before** seeing any HardGate results | TBD |
| Include joint **velocity** limits in the gate? | Baseline-v1 almost never hits them (about 0.05 steps per episode on stairs), so they may add nothing | TBD |
| **Eval stair shape** | Training climbs out of a pit (7 rises); the spec puts robots 0.5 m inside the patch edge for a straight climb within 6 m. Pit or straight climb? | C |
| Do the eval levels need recalibration? | The spec planned to recalibrate after the first Baseline eval. Baseline-v1 trains up to about row 4.8 on stairs (~11-12 cm, estimate) | C |
| Terrain level still rising at 15k | Stairs and ramp `level_mean` were still going up at the end. Accept (same budget for all) or extend all runs? | Team |
| Spec says the policy is "blind (no height scan), like the original paper" | Wrong twice: the paper's policy is perceptive (108 height points), and our v1 policy is perceptive too (187). The spec should be revised | C |
| GPU time | 12 runs x ~12.5 h is about 150 GPU-hours. Use teammates' machines; keep the same versions (see docs/reference/setup.md) and check with `compare_env_yaml.py` | Team |
