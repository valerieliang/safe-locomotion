## Final checkpoint (row_sweep, mean over rows 0-9)

| variant | terrain | distance | jl_per_m | contact_per_m | fall_rate | n_seeds |
|---|---|---|---|---|---|---|
| Baseline | ramp | 7.513 | 4.821 | 0.010 | 0.006 | 1 |
| Baseline | stairs | 7.435 | 2.509 | 0.195 | 0.000 | 1 |
| RewardPenalty | ramp | 6.217 | 0.768 | 0.005 | 0.004 | 1 |
| RewardPenalty | stairs | 5.380 | 0.493 | 0.019 | 0.008 | 1 |
| HardGate | ramp | 7.668 | 8.789 | 0.010 | 0.018 | 1 |
| HardGate | stairs | 7.493 | 6.880 | 0.279 | 0.008 | 1 |
| SoftScore | ramp | 7.664 | 7.028 | 0.016 | 0.042 | 1 |
| SoftScore | stairs | 7.185 | 6.726 | 0.309 | 0.036 | 1 |
| Adaptive | ramp | 7.571 | 12.397 | 0.014 | 0.052 | 1 |
| Adaptive | stairs | 7.067 | 12.131 | 0.321 | 0.096 | 1 |

## End of training (mean of the last 100 iterations)

| variant | seed | iterations | stairs_level | ramp_level | flat_level | stairs_jl_steps | ramp_jl_steps | stairs_contact_steps | stairs_fell | frac_far | frac_blocked | episode_length |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0 | 15000 | 4.78 | 4.56 | 5.45 | 39.90 | 53.87 | 1.55 | 0.02 | nan | nan | 997.00 |
| RewardPenalty | 0 | 15000 | 2.91 | 3.81 | 5.30 | 7.38 | 6.32 | 0.21 | 0.02 | nan | nan | 997.72 |
| HardGate | 0 | 15000 | 3.13 | 4.42 | 5.44 | 45.58 | 49.13 | 1.09 | 0.02 | 0.57 | 0.18 | 997.80 |
| SoftScore | 0 | 15000 | 3.53 | 5.18 | 5.91 | 43.65 | 48.43 | 1.30 | 0.03 | 0.56 | 0.20 | 996.55 |
| Adaptive | 0 | 15000 | 2.45 | 4.16 | 5.47 | 41.62 | 41.56 | 1.11 | 0.02 | 0.59 | 0.22 | 997.28 |
