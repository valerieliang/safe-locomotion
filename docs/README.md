# Documentation index

The study asks how far changing **only** the curriculum's promotion rule can go. Start with `study/`.

| Folder | Doc | What it covers |
|---|---|---|
| study | [question.md](study/question.md) | The question, why it is asked this way, what would count as an answer |
| study | [experiments.md](study/experiments.md) | Control, curriculum-only rules, reward reference |
| study | [results.md](study/results.md) | Results, figures, limits of the evidence |
| reference | [setup.md](reference/setup.md) | Install, tested versions, train / watch / record, adding a variant |
| reference | [environment.md](reference/environment.md) | Scene, terrain, observations, commands, curriculum |
| reference | [rewards.md](reference/rewards.md) | Reward terms and penalties |
| reference | [training.md](reference/training.md) | PPO settings and training procedure |
| reference | [logging_and_tools.md](reference/logging_and_tools.md) | Run folders, TensorBoard tags, scripts |
| reference | [training_log_guide.md](reference/training_log_guide.md) | Reading the RSL-RL console log |
| reference | [changes_vs_upstream.md](reference/changes_vs_upstream.md) | What differs from unitree_rl_lab |
| reference | [terrain_spec.md](reference/terrain_spec.md) | Held-out evaluation spec (not yet run) |
| history | [experiment_log.md](history/experiment_log.md) | Every run, including failures |
| history | [decisions.md](history/decisions.md) | Decisions made, open items |
| history | [runbook.md](history/runbook.md) | What was to be run, in order |
| course | [heuristic_track.md](course/heuristic_track.md) | Presentation / rubric talking points |

Documents in `history/` and `terrain_spec.md` were written while the project's working hypothesis was that safety
gating would help. They are kept as records; the current framing is the one in `study/`.
