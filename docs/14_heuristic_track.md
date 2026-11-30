# Heuristic track: talking points

Project rubric (55 %): paper summary (15) + in-class presentation (20) + proposed improvement (10) + evidence (10).
Track chosen: **Heuristic**, i.e. empirically demonstrate the improvement. Paper: Rudin, Hoeller, Reist, Hutter,
*Learning to Walk in Minutes Using Massively Parallel Deep RL* (CoRL 2021).

All numbers below come from the repo's results (commit `794010b`, `results/` and `runs/runs.csv`) and are **one seed per variant**
(training seed 0). Decision: we do not add seeds; every results slide carries the footer "single seed (0), no confidence intervals".

---

## 0. DECIDED: the proposal is A (safety gating); B is future work

Decision: the report and slides present only what the code and results support. Proposal A is the proposal; Proposal B is a one-paragraph
"next step" with no claims of results. (The pasted LaTeX Section 5 still describes B and must be rewritten around A; `report/main.tex` is not in this repo.)

Background for the decision:


|                                                               | What it is                                                                              | Status                                                            |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| **Proposal A: safety-gated promotion** (HardGate/SoftScore/Adaptive, RewardPenalty control) | Promote a robot only if it walked far **and** safely                                    | **Implemented, trained, evaluated** (5 runs, 15k iterations each) |
| **Proposal B: adaptive terrain allocation** (LaTeX Section 5) | Re-assign parallel environments to terrain categories in proportion to unmet competence | **Not implemented, no results**                                   |

The heuristic track needs *evidence* for the proposed improvement (10 pts). Only Proposal A has any. Pick one framing before the
presentation:

1. **Recommended: make A the proposal, B the future work.** Rewrite LaTeX Section 5 around safety gating and move allocation to a
   closing "next step" paragraph. It is the only honest way to present evidence, and the A results are real.
2. **Keep B as the proposal** only if there is time to run it: it needs a category sampler, a per-category competence estimate, a
   reset-time terrain assignment and at least a fixed-vs-adaptive comparison. That is another ~12 h per run. Not recommended now.
3. **Present both, honestly labelled:** A is the tested extension, B is a motivated but untested idea. Use the per-type training curves
   (section 5.5 below) as *motivating* evidence for B and say clearly it is not a test of B.

The rest of this file assumes option 1 or 3. `report/main.tex` already describes Proposal A; the pasted LaTeX describes B.

---

## 1. One-sentence pitch

Rudin et al. send a robot to harder terrain when it walks far enough; we ask whether requiring it to also walk **safely**
makes a safer policy at little capability cost, and test that on a 29-dof Unitree G1 in Isaac Lab against both the original rule and
a "just penalise unsafe behaviour harder in the reward" control.

---

## 2. Paper summary (15 pts: main idea, related work, novelty, key steps, in your own words)

**Main idea.** Locomotion policies trained with PPO in minutes, not days, by running thousands of robots on one GPU, with a
game-style terrain curriculum. The contribution is a *training methodology and systems result*, not a new RL algorithm. Gain is in
wall-clock time (under 4 min on flat ground, under 20 min on rough terrain), not in sample efficiency.

**Novelty / key steps** (each is a slide-sized point):

1. **Everything on the GPU:** simulation, observations, rewards, inference and PPO updates, so no CPU-GPU transfer bottleneck.
2. **Many robots, short rollouts:** batch size B = N x T. More environments give less-correlated samples; the cost is a shorter
   rollout T, so GAE has less observed reward and leans on the critic. Paper's sweet spot (Sec. 4.1): 2048-4096 robots, batch ~100k-200k; it says the algorithm struggles with fewer than 25 consecutive
   steps (0.5 s). Its deployed policy (Sec. 4.2) used 4096 robots, batch 98,304 (T = 24 per its appendix table). Our runs use the paper's deployed setting: 4096 x 24 = 98,304 samples/iter.
3. **Population-based terrain curriculum:** 8 x 8 m tiles, five terrain types (flat, slope, rough, discrete obstacles, stairs) at increasing
   difficulty. A robot is promoted if it walks past the border of its tile, demoted if it walked less than half its commanded distance, and looped back to a random level when it clears the top (to avoid catastrophic forgetting).
   No learned task generator; the *distribution of levels* tracks policy competence. Each robot has its own level.
4. **One policy for all terrains (no teacher-student; the paper leaves that merge to future work)**, a shared reward of nine terms, and a
   108-point height-scan observation. Deployed on ANYmal C (terrain from a lidar elevation map). Transfers to ANYmal hardware.

**Related work to name** (check each citation against the paper before presenting): Isaac Gym / massively parallel simulation; PPO and GAE;
Hwangbo et al. 2019 (actuator network); Lee et al. 2020 (the curriculum is "inspired by" it); Miki et al. (teacher-student, perceptive ANYmal); POET / AllSteps-style curricula. Do **not** cite prioritized level replay as the paper's related work: it is not in the text I checked.

**Gap that motivates our extension.** The paper's curriculum adapts *difficulty within a category* using a distance-only test. Distance
says nothing about *how* the robot got there (riding joint limits, banging a knee on a stair, a near-fall).

**Optional depth from the writeup (good for Q&A, not for the main talk):**

- Effective batch size under within-environment correlation: B_eff = B / [1 + 2 sum (1 - k/T) rho(k)]. With rho(k) = 0.8^k the penalty
  tends to 9 for long T and is 1 at T = 1.
- Truncated GAE: with gamma = 0.99 and lambda = 0.95, z = 0.9405; at L = 24 about 23 % of the geometric trace weight lies beyond the rollout
  boundary (boundary-error coefficient gamma z^23 ~ 0.24), and ~51 % averaged over positions in a 24-step rollout. (I rechecked this
  arithmetic; the numbers hold.) These are weights, not measured advantage errors. This is our own analysis: the paper does not discuss truncated GAE at the rollout boundary, so do not attribute it to Rudin et al.

---

## 3. Proposed improvement (10 pts: non-trivial, broadly understood)

**Safety-gated terrain promotion.** Keep PPO, rewards, network, terrain and batch shape. Change only the promotion test.

Per-episode safety quantities (from a zero-valued, read-only reward term, see section 5.1): fall, joint-limit step fraction `jl`,
undesired-contact step fraction `con`. Let `d` be distance walked, tile half-size 4 m.


| Variant | Rule                                                                                                     | Purpose                                                   |
| --------- | ---------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| **Baseline**  | promote iff d > 4 m (Rudin)                                                                              | baseline                                                  |
| **RewardPenalty**  | Baseline's rule, reward weights x10 on `dof_pos_limits` (-5 -> -50) and `undesired_contacts` (-1 -> -10)       | control: separates "safer curriculum" from "safer reward" |
| **HardGate**  | d > 4 m AND no fall AND jl <= 5 % AND con <= 0.5 %                                                       | hard gate                                                 |
| **SoftScore**  | 0.5 min(1, d/4) + 0.5 safety >= 0.75; safety = 0 after a fall, else 1 - clip(0.5 jl/5 % + 0.5 con/0.5 %) | soft score: trade distance for safety                     |
| **Adaptive**  | HardGate with thresholds shrinking linearly with level, to 40 % at row 9 (5 %/0.5 % -> 2 %/0.2 %)              | stricter where terrain is harder                          |

Demotion is identical everywhere. Why it counts as non-trivial: it changes the training *data distribution* with a safety signal the
reward does not directly see; RewardPenalty is the necessary control without which any safety gain could simply be reward shaping.

**Hypothesis stated up front (so the result is a real test):** gating gives safer policies at each difficulty level at little cost in
distance walked. *(This hypothesis was largely not supported, see section 5.)*

**Second idea, untested (Proposal B, adaptive terrain allocation):** reassign environments to terrain categories by unmet competence,
q_c = eps/K + (1 - eps) u_c / sum u, with u_c = (delta + 1 - s_c)^alpha. Idealised budget argument: with fixed fractions the cost is
max_c m_c / q_c, minimised by q_c proportional to remaining demand m_c; uniform needs K max m_c (e.g. 20 M vs 10 M transitions for
demands (1,1,1,3,4) M). That is a model argument, not an experiment.

---

## 4. Presentation plan (20 pts: ~15 min talk + 5 min questions)


| Min   | Slide(s)       | Content                                                                                                                             |
| ------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| 0-1   | Title + pitch  | Section 1 sentence                                                                                                                  |
| 1-3   | Why it matters | Minutes-not-days training; GPU-resident pipeline                                                                                    |
| 3-6   | The paper      | Batch = N x T trade-off (one slide with the 4096 x 24 sweet spot), terrain curriculum rule (one slide, the promote/demote equation) |
| 6-7   | The gap        | Distance-only promotion; example: a robot "succeeds" while riding joint limits                                                      |
| 7-9   | Our extension  | Variants table (section 3); stress that RewardPenalty is the control                                                                           |
| 9-10  | Setup          | G1 29-dof, Isaac Lab, 187-ray height scan, flat/stairs/ramp x 10 rows, 4096 x 24, 15k iterations, 1.47 B samples, ~12-16 h/run      |
| 10-13 | Results        | Pareto plot (capability vs safety), table in section 5.2, terrain level over training, gate "refused" fraction                      |
| 13-14 | Honest reading | What did and did not work; caveats                                                                                                  |
| 14-15 | Next steps     | Seeds, held-out eval, ramp-row-0 mystery, adaptive allocation                                                                       |

Demo-able assets: `play.py ... --video --terrain_type stairs --terrain_row 8` videos for Baseline vs RewardPenalty vs Adaptive on the same row.

---

## 5. Evidence (10 pts: heuristic track, empirical demonstration)

### 5.1 Setup that makes the comparison credible

- Identical environment, PPO settings, 15,000 iterations and seed 0 for all five; `compare_env_yaml.py` shows each variant differs from Baseline
  only in its intended setting.
- The safety counters are *logging only*: a 2-iteration run with and without them has bit-identical losses, rewards and episode lengths.
- Always evaluate the **final checkpoint** (`model_14999.pt`); no checkpoint picking.
- Evaluation here is `row_sweep.py`: 50 robots per (terrain type, row), one 20 s episode, constant 0.5 m/s command, training terrain.

### 5.2 Final-checkpoint results (rows 0-9 averaged)


| Variant | Stairs dist (m) | jl steps/m | contact steps/m | fall  | Ramp dist (m) | jl steps/m | fall  |
| --------- | ----------------- | ------------ | ----------------- | ------- | --------------- | ------------ | ------- |
| Baseline      | 7.44            | 2.51       | 0.195           | 0.0 % | 7.51          | 4.82       | 0.6 % |
| RewardPenalty      | 5.38            | **0.49**   | **0.019**       | 0.8 % | 6.22          | **0.77**   | 0.4 % |
| HardGate      | 7.49            | 6.88       | 0.279           | 0.8 % | 7.67          | 8.79       | 1.8 % |
| SoftScore      | 7.19            | 6.73       | 0.309           | 3.6 % | 7.66          | 7.03       | 4.2 % |
| Adaptive      | 7.07            | 12.13      | 0.321           | 9.6 % | 7.57          | 12.40      | 5.2 % |

Mean terrain level at end of training (stairs / ramp / flat): Baseline 4.78/4.56/5.45; RewardPenalty 2.91/3.81/5.30; HardGate 3.13/4.42/5.44;
SoftScore 3.53/5.18/5.91; Adaptive 2.45/4.17/5.47.

### 5.3 How to read it (say this, not more)

1. **Reward shaping beat curriculum gating on safety.** RewardPenalty cuts joint-limit use ~5-6x and contacts ~10x, but pays for it: ~28 % less
   stairs distance and a lower final level (2.9 vs 4.8). So there *is* a safety-capability trade-off, and RewardPenalty sits at the safe end.
2. **Gating did not make the policy safer.** HardGate/SoftScore/Adaptive walk as far as Baseline but hit joint limits ~2-5x more per metre, also on easy rows, and
   fall more (Adaptive worst: 9.6 % on stairs). The strictest gate gave the worst safety numbers, the opposite of the hypothesis.
3. **The gates were not dormant**, which rules out "the threshold never bit": 56-59 % of resetting robots were far enough, 18-22 % were
   refused (about a third of Baseline's promotions). The gated curricula were slower (lower stairs level for HardGate/Adaptive).
4. **Tracking and survival during training were indistinguishable** (tracking reward 0.83-0.85, episode length ~997/1000), so the
   differences are in *how* the policy moves, not in whether it works.

### 5.4 Why might gating fail? (hypotheses; none tested, label them that way)

- The gate only changes which terrain a robot is sent to. The reward and thus the gradient never penalise joint-limit use more,
  so the policy has no direct reason to change its gait.
- Baseline's reward already penalises joint limits (-5), contacts (-1), orientation and falling (-200), so the baseline is already fairly safe and
  the headroom for a curriculum-only fix is small.
- The 5 % joint-limit threshold (50 of 1000 steps) is near Baseline's own average (~40 on stairs), so the gate trims the tail of the
  distribution rather than selecting a safe regime.
- Gating slows progress, so gated robots spend more of training on hard rows with an unsafe gait *before* being promoted, rather than
  learning a safe gait on easy rows. (Plausible, but no evidence collected.)

### 5.5 Evidence that motivates the allocation idea (not a test of it)

Per-type training curves show flat terrain plateauing around iteration 6k (Baseline: ~5.5, "plateau since ~6k") while stairs and ramp are still
rising at 15k (~4.8, ~4.6). So a fixed 20 % of the environments stays on flat terrain the policy has already mastered. This is the
observation Proposal B would exploit. Stating it as motivation is fine; claiming a sample-efficiency gain is not.

### 5.6 Limitations to say out loud

- **One seed per variant.** No confidence intervals. The Baseline-vs-S gaps in joint-limit use are large (2-5x) but could still partly be seed
  variation. The most valuable single addition is seeds 1 and 2 for Baseline, RewardPenalty and HardGate (the repo already builds 95 % CIs automatically).
- **Proxy evaluation:** training terrain, one command (0.5 m/s), fallen robots included in per-metre rates. The held-out grid in
  `11_terrain_spec.md` (seed 1234567, friction, tracking error) was not run.
- **Unexplained ramp-row-0 effect:** every gated variant falls there (HardGate 92 %, SoftScore 80 %, Adaptive 58 % survival) and Baseline/RewardPenalty do not (100 %). Find out
  why before the talk (a video of Adaptive on that row), because it is the sort of thing a question will land on.
- **Thresholds are untuned first guesses.** A sweep over the thresholds would test whether *any* gate setting helps.
- SoftScore was resumed after a crash (iteration 5,300); HardGate was trained on a different GPU.

---

## 6. Likely questions and honest answers


| Question                                               | Answer                                                                                                                                                                                            |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Did your improvement work?                             | Not as hypothesised. Gating didn't improve safety and the strictest gate hurt it. The reward penalty did improve safety, at a capability cost.                                                    |
| Is that a failure for the heuristic track?             | The track asks for evidence on the proposal. We have a controlled, negative-and-informative result plus a working control (RewardPenalty); we should not oversell it.                                        |
| Why is RewardPenalty even in a curriculum project?                | Without it a safety gain could be reward shaping. It shows the safe end of the trade-off and shows the curriculum alone doesn't reach it.                                                         |
| Why would a stricter gate be *less* safe?              | Untested. See 5.4: gate does not touch the gradient, and slower promotion may mean more time on hard rows with an unsafe gait.                                                                    |
| Could this be seed noise?                              | Possibly in part. One seed. The effect sizes are large but we have no CI; adding seeds is the first next step.                                                                                    |
| Why a humanoid when the paper used a quadruped?        | The G1 is what we could run (Unitree provides a task); it's a harder balance problem, so safety matters more. Our reward set is Unitree's, not the paper's nine terms (see `docs/03_rewards.md`). |
| Do your results say anything about the paper's claims? | Only that its curriculum rule transfers to a humanoid with a height scan (Baseline reaches stairs row ~4.8 of 9, still rising). We did not test the paper's parallelism claims.                         |
| Training time?                                         | 12.3-16 h per run on one GPU, ~1.47 B samples; not comparable to the paper's minutes (different robot, perception, 15k iterations).                                                               |
| What would you do with another week?                   | Seeds 1-2 for Baseline/RewardPenalty/HardGate; held-out eval; threshold sweep; video of ramp row 0; then adaptive allocation.                                                                                            |

---

## 7. To do before the talk

- [x] Resolve section 0: **A is the proposal, B is future work.** LaTeX rewritten in `report/main.tex` (compiles, 8 pages; gating is the proposal, allocation is a future-work section).
- [x] Seeds: **single seed**, stated on every results slide.
- [ ] Ramp-row-0 falls. What this means: in the evaluation sweep (`row_sweep.py`), on the *easiest* ramp (row 0, 2.9-5.9 deg) the three
  gated policies HardGate/SoftScore/Adaptive have robots that fall (survival 92 % / 80 % / 58 %) while Baseline and RewardPenalty never do (100 %), and no variant falls on
  ramp rows 1-6. It is odd because the easy ramp should be the safest place. We do not know the cause. To answer a question about it,
  record a video of Adaptive on that row (command in `docs/10_results.md` section 6) and say what you see; otherwise say "unexplained, 
  single seed, possibly a gap in what the gated policy saw on row 0 during training".
- [ ] Held-out evaluation. What this means: our numbers come from `row_sweep.py`, which tests on the **same terrain the policies trained on**
  with one fixed command (0.5 m/s). The proper test (`11_terrain_spec.md`) uses fresh terrain generated with a reserved seed (1234567), plus
  different friction values and several commands. We did not run it, so on every results slide say: "proxy evaluation on training terrain".
  Running it is optional and not needed if the slide says that.
- [x] Stale docs: not deleted (see below); `docs/01`, `06`, `08` updated to point to `docs/10_results.md` for results.
- [x] Rudin et al. check: main text (Secs. 1-5) verified against `rudin22a.pdf`. The supplementary material (hyperparameter table, minibatches, epochs, T = 24) is **not** in that PDF; marked `	odo` in `report/main.tex` for the final pass. Earlier notes below came from the arXiv HTML. Corrections already applied above:
  - 0.5 s corresponds to **25** steps in the paper; our T = 24 matches its deployed setting but is not "0.5 s" in the paper's wording.
  - The paper says **"5 runs"** (Fig. 4: average and std over 5 runs), not seeds; Fig. 4 is the robots / batch-size sweep (4a reward vs robots,
    4b training time, 4c reward vs time).
  - Promotion: "walk past the borders of its terrain", not "far enough"; demotion: less than half the distance required by the target velocity.
  - Five terrain types (not our three); the number of difficulty levels is not stated in the main text.
  - One policy for all terrains; teacher-student is *not* used (it is Miki et al., and a future-work merge).
  - The MLP size (512-256-128) and ELU are **not** stated in the main text, so do not present them as the paper's. PPO hyperparameters
    (gamma 0.99, lambda 0.95, clip 0.2, 5 epochs, entropy 0.01, KL 0.01) are from the appendix and only seen via a summary: check Table 3 in the PDF.
  - Truncated-GAE analysis in section 2 is ours, not the paper's.
