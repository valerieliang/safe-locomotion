# patches/

`unitree_b0_terrain.patch` is **historical**. It is a diff against upstream unitree_rl_lab
(commit `4960b84`) for the run-4 B0 setup: full command ranges from the start, speed curriculum
disabled, no termination penalty, no terrain-relative height terms.

It does **not** describe the current B0. The source of truth is
`source/safe_locomotion/safe_locomotion/tasks/g1/velocity_env_cfg.py` (see its header for the list of
changes vs. upstream) together with `tasks/mdp/terrain_relative.py`.
Do not apply this patch to reproduce current B0 runs.
