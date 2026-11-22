# Final talk — 15 minutes, slide by slide

Stage: stage-5-report · Author: Baruh (agent) · Date: 2026-11-20 · Status: **draft, main results
missing** · Plan: [`../../final-report-outline.md`](../../final-report-outline.md) §8 · How to turn
this into a deck: [`README.md`](README.md)

Rules for this file:
- Every number comes from a committed record or report, named in the slide's **Source** line.
  Anything not yet measured is a visible `[[TBD: ...]]`. Pilot numbers (≤ 100k steps) are marked
  "pilot" on the slide itself, never presented as results.
- Figures use the report's IDs (F1–F8, T1–T8 in the outline §5). Planned PNGs go to
  `public/reports/final/figures/` and are made by one plotting script from committed
  `metrics.csv` / `eval.csv` files (stage-5 README); until then the slide says which record it needs.
- Videos are **not in git** ([ASSETS.md](../../../stages/stage-0-environment/ASSETS.md)): clips are
  recorded from checkpoints into `runs/<stage>/<run-name>/videos/` on the producing machine and
  copied next to the deck on the presentation laptop. No live training and no live emulator.
- Citations are author-year; the list is at the end. Check every entry against the source before
  the talk (outline §6).
- The final deck goes to `public/submissions/` only after Baruh or Michel approves (🔒).

Speakers: four (Baruh, Michel, Alon, Ori), switching at section boundaries. Who presents which
block is not decided (roles are "proposed, not final"); the plan below uses blocks A–D.
Rehearse to **14:00** to keep a one-minute buffer.

## Time budget

| # | Slide | Block | Minutes | Cumulative |
|---|---|---|---|---|
| 1 | Title and the question | A | 0.50 | 0.50 |
| 2 | The task: why Mario is hard for RL | A | 1.00 | 1.50 |
| 3 | Problem formulation: the MDP | A | 1.50 | 3.00 |
| 4 | Algorithms: Double DQN vs PPO, and why | B | 1.50 | 4.50 |
| 5 | Implementation and reproducibility | B | 1.00 | 5.50 |
| 6 | Protocol and metrics | B | 1.00 | 6.50 |
| 7 | The floor: what "no learning" scores | C | 0.50 | 7.00 |
| 8 | Result 1: DQN vs PPO | C | 2.00 | 9.00 |
| 9 | Result 2: reward shaping and reward hacking | C | 1.50 | 10.50 |
| 10 | Hyperparameter tuning | C | 0.75 | 11.25 |
| 11 | Result 3: generalization 1-1 → 1-2 | D | 1.25 | 12.50 |
| 12 | Demo: success and failure clips | D | 1.00 | 13.50 |
| 13 | Discussion and limitations | D | 1.00 | 14.50 |
| 14 | Conclusion | D | 0.50 | 15.00 |
| | **Total** | | **15.00** | |
| B1–B6 | Backup slides (questions only, not timed) | — | 0 | |

Differences from the outline §8 plan: a separate demo slot (slide 12, 1 min) replaces the clips
that were spread over slides 2, 9 and 10; tuning moves next to reward shaping (both are stage 3);
reward shaping 2.0 → 1.5 min and generalization 1.5 → 1.25 min pay for the demo.

---

## Slide 1 — Title and the question (0:30)
**On the slide**
- *Learning to Play Super Mario Bros: Comparing RL Algorithms, Reward Functions, and
  Generalization*
- Baruh, Michel, Alon, Ori · Introduction to Reinforcement Learning (214.3704), University of
  Haifa · [[TBD: talk date]]
- One line: *Under one step budget, which algorithm and which reward get Mario furthest on 1-1 —
  and does it carry over to 1-2?*
- Repo + commit of the final run set: [[TBD: final commit hash]]

**Figure:** one 1-1 frame (raw 240×256 screen), from F1.

**Speaker notes:** Name the three questions in one breath: algorithm, reward, generalization.
Say up front that success means reaching the flag and getting far, not collecting reward points.

**Source:** project-background.md (title, team, course).

---

## Slide 2 — The task: why Mario is hard for RL (1:00)
**On the slide**
- Input is pixels only; the goal (the flag, about 3,100 x-pixels away on 1-1) is sparse and far.
- Delayed consequences: a jump decides survival tens of frames later.
- One mistake ends the episode: single-stage envs terminate on the first death.
- Same mechanics, new levels → a clean generalization test.
- 5-second clip of 1-1 (any agent; random play is fine here).

**Figure:** clip `intro_1-1.mp4` (see slide 12 for the asset list); fallback: F1 frame strip.

**Speaker notes:** This is the motivation from the report's §1. Mention the Atari line of work
(Bellemare et al., 2013; Mnih et al., 2015) in one sentence: Mario has the same properties and adds
level-to-level transfer (Cobbe et al., 2019).

**Source:** stage-3 README (≈ 3,100 progress points for a whole level); stage-1 report
(termination on the first death).

---

## Slide 3 — Problem formulation: the MDP (1:30)
**On the slide** (T1, compressed)

| | |
|---|---|
| State | 4 × 84 × 84 uint8: last 4 agent-step frames, grayscale, resized; ÷255 in the network |
| Actions | {right, right+A}, each held for 4 emulator frames |
| Reward | sum over 4 frames of the 9.1.0 default (7 terms, **clipped to ±15 per frame**) — or our shaped reward (slide 9) |
| Dynamics | deterministic NES emulator, deterministic reset |
| Episode end | first death or flag (terminated); optional step cap (truncated, still bootstraps) |
| γ | DDQN 0.9 (tutorial), PPO 0.99 [[TBD: team decision 2, DDQN gamma]] |
| Train / test | 1-1 / 1-2, never tuned on 1-2 |

- Strictly a POMDP (hidden enemy timers, clock, sub-pixel position); the 4-frame stack makes speed
  and direction observable.
- **Return ≠ success:** we score by completion and max x-progress.

**Figure:** F1 (preprocessing pipeline: RGB → gray → 84×84 → stack of 4).

**Speaker notes:** Two points the graders look for. (1) Determinism: a deterministic policy
replays one identical episode, so evaluation needs perturbation (slide 6). (2) The ±15 clip: the
default −25 death penalty arrives as at most −15 and the +50 completion bonus as at most +15, next
to ≈ 3,100 progress points per level, so the default reward barely tells the agent that dying or
finishing matter. That is the motivation for slide 9. With two actions, holding A gives one jump
only; the agent controls jumps by alternating the actions.

**Source:** final-report-outline.md §3 "2. Problem formulation" and T1;
`public/project/src/baseline_ddqn/env.py`; stage-3 README (default reward terms, clip);
stage-1 report (one jump per held A).

---

## Slide 4 — Algorithms: Double DQN vs PPO, and why (1:30)
**On the slide**
- **Double DQN** (van Hasselt et al., 2016) on the DQN recipe (Mnih et al., 2015): off-policy,
  replay buffer 100k, target network synced every 10k steps, the online net picks a′ and the
  target net scores it (fixes max-based overestimation). Port of the PyTorch Mario tutorial.
- **PPO** (Schulman et al., 2017): on-policy actor-critic, clipped surrogate, 8 parallel envs;
  Stable-Baselines3 2.9.2 (Raffin et al., 2021) with rl-zoo Atari settings.
- **Same CNN trunk for both:** conv 8×8/4 (32) → 4×4/2 (64) → 3×3/1 (64) → 512 (the "Nature" CNN
  shape); DDQN head 512 → 2 Q-values, PPO heads 512 → 2 logits and 512 → 1 value.
- Why these two: one value-based and one policy-gradient method from the syllabus, both standard
  for discrete-action pixel control — the comparison is the core experiment.

**Figure:** F2 (network diagrams, shared trunk, two heads).

**Speaker notes:** Fairness in one sentence: same env, observation, action set, network shape,
step budget and evaluation; each algorithm keeps its own standard hyperparameters, so we compare
"DDQN as commonly configured" with "PPO as commonly configured". Do not claim tuned agents.

**Source:** stage-2 README §1–2 (fairness table, algorithm settings).

---

## Slide 5 — Implementation and reproducibility (1:00)
**On the slide**
- Stack: Python 3.13, PyTorch 2.14, Gymnasium API, gym-super-mario-bros 9.1.0 / nes-py 9.0.1, SB3
  2.9.2. Tutorial ported to the 5-tuple API and the 9.x reward (7.x and 9.x returns are not
  comparable).
- One env builder for both algorithms (`baseline_ddqn.env.make_env`), one evaluator
  (`mario_common.evaluate`), one reward wrapper (`shaping`).
- Every run: one `python <script>.py --out <dir>` call, writes `metrics.csv` + `summary.json`
  (config, commit, versions), stops cleanly on a `STOP` file.
- Self-tests per package + `repro_check.py`: a clean clone runs every self-test, replays the
  stage-1 floor and a committed DDQN record to the digit. [[TBD: final repro_check result on the
  final commit]]
- Compute: GTX 1080 PC (DDQN ≈ 80.8 steps/s, PPO pilot ≈ 735 training steps/s) and Alon's
  RX 7900 XTX node.

**Figure:** none (or a one-line pipeline diagram: env → wrappers → agent → `--out`).

**Speaker notes:** This slide answers "implementation quality". Keep it to the three habits:
one code path, one command per run, self-checks from a clean clone.

**Source:** stage-1 report (80.8 steps/s); stage-2 README (PPO pilot 734.9 steps/s, SB3 version);
stage-1 RUN.md (listener outputs, STOP); stage-5 README (repro check).

---

## Slide 6 — Protocol and metrics (1:00)
**On the slide**
- Budget: **1M agent steps** per run (fallback 500k for all runs), seeds 0, 1, 2 per algorithm
  [[TBD: confirm the budget the main runs used]].
- DDQN exploration: linear ε 1.0 → 0.05 over the first 10 % of the budget (the tutorial's decay is
  still 0.78 after 1M steps) [[TBD: team decision 1]].
- Evaluation every 50k steps, 10 episodes, ε = 0.05 + random start of 0–30 steps, fixed eval seed
  1000 — because a greedy policy on a deterministic emulator is one episode.
- Final number = mean of the last 3 evaluation points (not the best point).
- Metrics: completion rate, max x (mean, median, share past x = 296 / 1,000 / 2,000), steps to
  first reach x = 1,000 and to the first flag, all 3 seed values + mean ± std; return only
  secondary.

**Figure:** none; optional small timeline (train → eval every 50k).

**Speaker notes:** Stress "reward ≠ success" and "tuning never touches 1-2". If asked why
ε = 0.05 at evaluation: it is the Mnih et al. (2015) evaluation setting, and here it is also the
main source of episode diversity.

**Source:** stage-2 README §1, §3, §4 (all protocol values; marked PROPOSAL there until the team
decides); stage-1 report (ε at 1M = 0.779).

---

## Slide 7 — The floor: what "no learning" scores (0:30)
**On the slide** (T3, compressed; 1-1, stage-1 evaluator)

| Policy | Completion | Mean max_x | Mean return |
|---|---|---|---|
| Always-Right | 0 | 296 (dies at the first Goomba, every time) | 231.0 |
| Random (90 episodes, 3 seeds) | 0 | 661.7 | 572.8 |

- Random gets past the first Goomba in 62 % of episodes and past x = 1,000 in 17 %.

**Figure:** T3 as a table; the two floor values reappear as horizontal lines on F3.

**Speaker notes:** Every learned number later is read against these lines. Note that the stage-2
evaluator perturbs episodes, so the floor is re-measured with it [[TBD: random floor under the
final evaluation protocol]] (the stage-4 tooling check measured 828.7 on 1-1 with 10 episodes,
eval seed 1000 — a tooling number, not the final floor).

**Source:** stage-1 report `baselines-and-pilot.md` (T3);
`experiments/stage-1-baseline/2026-11-19_baselines-1-1/`; stage-4 `evaluator-check-2026-11-20.md`.

---

## Slide 8 — Result 1: DQN vs PPO (2:00)
**On the slide**
- F3: evaluation mean max_x and completion rate vs agent steps, seed mean + min–max band, both
  algorithms, floor lines. [[TBD: stage-2 main runs, 3 seeds × 2 algorithms]]
- T4 (headline row per algorithm): completion rate, mean max_x, share past 1,000 / 2,000, steps to
  x = 1,000, steps to first flag, seed std. [[TBD: stage-2 main runs]]
- One-sentence answer to question 1. [[TBD: stage-2 report]]

**Figure:** F3 (`figures/F3_dqn_vs_ppo.png`, from `public/experiments/stage-2-dqn-vs-ppo/`
[[TBD: records not committed yet]]).

**Speaker notes:** Lead with completion and max x, then sample efficiency, then variance across
seeds; return last. Show all three seed values, not only means. If the main runs are late, this
slide falls back to the pilots, labelled "pilot, 1 seed, ≤ 100k steps": DDQN last-100 training
episodes mean max_x 832.5 vs random floor 661.7 (+171, 95 % CI +66 to +276, but not clearly above
its own burn-in, +98, CI −29 to +226); PPO pilot pooled eval mean max_x 585.5. Those numbers do
**not** answer question 1.

**Source:** stage-2 README exit criteria 4–5 (main runs); stage-1 report (DDQN pilot); stage-2
README (PPO pilot).

---

## Slide 9 — Result 2: reward shaping and reward hacking (1:30)
**On the slide**
- Shaped reward **replaces** the default, per frame: signed progress (clip 5 px), +500 at the flag,
  −100 once at death, −0.1 per frame while stalled > 240 frames, −0.01 time cost; no clip.
- Example (scripted Always-Right, seed 0): default return 231.0, shaped 154.4 — same episode,
  different scale, which is why variants are compared on max x, completion and the default return,
  never on their own return.
- F4: default vs shaped curves, same algorithm, 3 seeds. [[TBD: stage-3 main runs]]
- Reward-hacking check (F5): stall share, jump share, score/coin gain, heuristic flags.
  [[TBD: stage-3 hacking table]]

**Figure:** F4 + a small F5 inset (`figures/F4_shaping.png`, `figures/F5_hacking.png`)
[[TBD: stage-3 records]].

**Speaker notes:** Explain why the default reward needs help (slide 3: the ±15 clip hides death
and completion). Name the risks we watched: stalling, jump spam, suicide when stuck, over-caution,
score farming. If a hacking example exists, show its clip in slide 12.

**Source:** stage-3 README (shaped terms and defaults, scenario table, hacking-risk table).

---

## Slide 10 — Hyperparameter tuning (0:45)
**On the slide**
- Limited tuning of the better algorithm only: learning rate and batch size (and DDQN γ 0.99 as one
  variant if DDQN wins), on separate seeds, 1-1 only, reported apart from the main table.
- F6: final mean max_x vs learning rate / batch size. [[TBD: stage-3 tuning runs]]
- Chosen setting and how much it moved the result. [[TBD]]

**Figure:** F6 (`figures/F6_tuning.png`) [[TBD]].

**Speaker notes:** The guideline explicitly rewards hyperparameter exploration; say the selection
metric (mean max x on 1-1) and that no choice looked at 1-2.

**Source:** stage-3 README protocol step 7; stage-2 README §5 (fixed vs tuned).

---

## Slide 11 — Result 3: generalization 1-1 → 1-2 (1:15)
**On the slide**
- 1-2 is underground: under our grayscale conversion the sky-gray background (≈ 135) becomes
  black (mean ≈ 26, 72 % of pixels below 40); brick ceiling; first Goomba pair at x ≈ 180.
- Even chance play drops: random mean max_x 828.7 on 1-1 vs 652.1 on 1-2 (stage-4 evaluator check,
  10 episodes) → always read the gap next to the random gap.
- T6: final checkpoints of every main configuration on 1-1 and 1-2: gap, ratio, above-random on
  1-2. [[TBD: stage-4 run on the stage-2/3 final checkpoints]]

**Figure:** side-by-side 1-1 / 1-2 preprocessed frames + T6; F7 frame strip of a typical 1-2
failure [[TBD]].

**Speaker notes:** The point is not "it fails", it is *why*: the visual shift (palette) vs the
layout shift. PPO is reported both deterministic and sampled (the pilot showed deterministic
evaluation under-rates PPO). Never say a number was tuned on 1-2.

**Source:** stage-4 README §1–2; `reports/stage-4-generalization/evaluator-check-2026-11-20.md`.

---

## Slide 12 — Demo: success and failure clips (1:00)
**On the slide:** two or three short clips (≤ 20 s each), played from local files.

| Clip | What it shows | Recorded from | Status |
|---|---|---|---|
| `intro_1-1.mp4` (5 s, used on slide 2) | the task | any agent on 1-1 | [[TBD: record]] |
| `best_1-1.mp4` | the best final agent on 1-1 (furthest or a flag) | stage-2/3 final checkpoint, eval seed 1000 | [[TBD: record]] |
| `hacking.mp4` | a reward-hacking or hesitation episode, if one exists | stage-3 run | [[TBD]] |
| `fail_1-2.mp4` | the same agent zero-shot on 1-2 | stage-4 evaluation | [[TBD: record]] |

**Backup:** if video playback fails on the room's machine, switch to the frame-strip slide B6
(F7/F8 frame strips, static PNGs in the deck). Keep the MP4 files in the same folder as the deck
on a USB stick as well.

**Speaker notes:** Narrate what the agent does at each obstacle (first Goomba at x = 296, the first
pipe, the pits). No live emulator and no live training.

**Source / assets:** videos are not in git; they live in `runs/<stage>/<run-name>/videos/` on the
producing machine and are copied by hand ([ASSETS.md](../../../stages/stage-0-environment/ASSETS.md)).
Recording needs `render_mode="rgb_array"` and a writer, not implemented yet (stage-4 README §5).

---

## Slide 13 — Discussion and limitations (1:00)
**On the slide**
- Versus existing work: the PyTorch tutorial (Feng et al., n.d.) ran on gym-super-mario-bros 7.x
  with a different reward and 3 lives, so it is not directly comparable; the Atari results train
  far longer: DQN 50M frames (Mnih et al., 2015), PPO 10M timesteps = 40M frames (Schulman et
  al., 2017), vs our ≤ 1M agent steps = 4M frames. [[TBD: our interpretation after stage 2]]
- Why one algorithm won: sample reuse (replay) vs on-policy stability and parallel envs.
  [[TBD: stage-2 report]]
- Limitations: ≤ 1M steps; 3 seeds; deterministic emulator (diversity only from ε and random
  starts); one life per episode; 2-action set; tuning on short runs; mixed hardware (CUDA / ROCm)
  if any.

**Figure:** F8 (where agents die on 1-1: histogram of final x) [[TBD]].

**Speaker notes:** Be honest about the budget gap with the literature; it is the main reason our
absolute numbers are low. Mention the PPO pilot finding as an example of what short runs show:
at the default reward scale the policy collapsed early (approx_kl 0.52, clip fraction 0.75,
entropy from ≈ 0.68 to 0.03–0.07 within two updates) [[TBD: whether the main runs changed the
reward scale, decision 9]].

**Source:** final-report-outline.md §3 "5. Discussion"; stage-2 README (PPO pilot collapse).

---

## Slide 14 — Conclusion (0:30)
**On the slide**
- Q1 algorithm: [[TBD: one sentence from the stage-2 result]]
- Q2 reward: [[TBD: one sentence from the stage-3 result]]
- Q3 generalization: [[TBD: one sentence from the stage-4 result]]
- The lesson: measure success by progress and completion, against a non-learning floor, with
  perturbed evaluation and several seeds — reward and a single greedy episode both mislead.
- Future work: prioritized replay, curriculum over levels, larger action set, longer budgets.

**Figure:** none; repo link + commit hash.

**Speaker notes:** End on the lesson, then "questions". Backup slides follow.

---

## Backup slides (not timed; for questions)

### B1 — The default reward in full (T2)
Per frame: progress (new best x only, ≤ 5 px), time (clock change), death −25, score/100, 5 per
coin, 5 × power-up change, +50 at the flag; sum clipped to [−15, 15] by nes-py; the agent step sums
4 frames. **Source:** stage-3 README "default" table.

### B2 — Full hyperparameters (T7)
DDQN: lr 2.5e-4, Adam, SmoothL1, batch 32, learn every 3, sync 10k, buffer 100k, burn-in 10k,
γ 0.9, linear ε. PPO: 8 envs, n_steps 128, batch 256, 4 epochs, lr 2.5e-4 linear decay, clip 0.1,
ent 0.01, vf 0.5, max grad norm 0.5, γ 0.99, λ 0.95. **Source:** stage-2 README §2.
[[TBD: final values if any decision changes them]]

### B3 — Why perturbed evaluation
Always-Right reached the first Goomba in the same state 10 of 10 times even with a random
2-action prefix; the "mixed" start (NOOP / right / right+A) plus ε 0.05 gives distinct episodes.
**Source:** stage-2 README §3; `mario_common/evaluate.py` docstring.

### B4 — PPO: deterministic vs sampled evaluation (pilot)
Pilot final checkpoint, same eval seed: deterministic mean max_x 545.7 vs ≈ 1104 with sampled
actions (a scratch check). Stage 4 therefore reports both modes. **Source:** stage-2 README
(decision 8). [[TBD: final-run comparison]]

### B5 — Compute and throughput (T8)
GTX 1080: DDQN 80.8 steps/s overall, 5.6 GB peak host RAM with the 100k buffer; PPO pilot 734.9
training steps/s, ≈ 5.7 GB working set. Node estimates in stage-2 README §6. **Source:** stage-1
report; stage-2 README. [[TBD: measured node throughput of the main runs]]

### B6 — Frame strips (video fallback)
F7 (1-2 failure) and F8 (1-1 deaths) as static PNGs. [[TBD: figures]]

---

## References (author-year; full list with the report)
- Bellemare, M. G., Naddaf, Y., Veness, J., and Bowling, M. (2013). The Arcade Learning
  Environment: An evaluation platform for general agents. *JAIR* 47, 253–279.
- Cobbe, K., Klimov, O., Hesse, C., Kim, T., and Schulman, J. (2019). Quantifying generalization
  in reinforcement learning. *ICML 2019*.
- Feng, Y., Subramanian, S., Wang, H., and Guo, S. (n.d.). Train a Mario-playing RL agent. PyTorch
  tutorials. https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
- Kauten, C. (2018). Super Mario Bros. for OpenAI Gym (gym-super-mario-bros), used at version
  9.1.0. https://github.com/Kautenja/gym-super-mario-bros
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518,
  529–533.
- Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., and Dormann, N. (2021).
  Stable-Baselines3: Reliable reinforcement learning implementations. *JMLR* 22(268), 1–8.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). Proximal policy
  optimization algorithms. arXiv:1707.06347.
- van Hasselt, H., Guez, A., and Silver, D. (2016). Deep reinforcement learning with double
  Q-learning. *AAAI 2016*. arXiv:1509.06461.

Keep this list consistent with the report's `references.md` once it exists.
