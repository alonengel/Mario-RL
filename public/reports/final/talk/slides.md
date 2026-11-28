# Final talk — 15 minutes, slide by slide

Stage: stage-5-report · Author: Baruh (agent) · First draft 2026-11-20, numbers aligned with the
report draft 2026-11-22 (stage 2 updated to the agreed decisions and the node main runs the same
day; stage 3 main result and node stage 4 added 2026-11-23) · Status: **draft; stage-2 main result
final; stage-3 main result PRELIMINARY (decisions 2 and 4 not yet approved); stage 4 done for all
main checkpoints; tuning not run** · Plan:
[`../../final-report-outline.md`](../../final-report-outline.md) §8 · How to turn this into a deck:
[`README.md`](README.md)

Rules for this file:
- Every number comes from a committed record or report, named in the slide's **Source** line, and
  matches the report sections (`../sections/05-results.md`, `06-discussion.md`). Anything not yet
  measured is a visible `[[TBD: ...]]`. Pilot numbers (≤ 100k steps) are marked "pilot" on the
  slide itself, never presented as results.
- Stage-2 decisions 1–9 were agreed on 2026-11-22 (Baruh + Alon). The stage-3 slide carries the
  word **preliminary** until stage-3 decisions 2 and 4 are approved. PPO's score is its top action;
  sampled actions are shown as a second line.
- Figures are the report's files in `public/reports/final/figures/` (made by
  `public/project/scripts/make_figures.py`), so the deck and the report show the same plots:
  `fig_baselines.png`, `fig_eval_curves.png`, `fig_learning_curves.png`, `fig_ppo_stability.png`,
  `fig_shaping.png`, `fig_generalization.png` (GTX 1080 runs), plus `fig_stage2_node.png`,
  `fig_stage3_gtx.png` and `fig_stage4_all.png` (made by the stage-2, stage-3 and stage-4 records'
  analysis scripts, not by `make_figures.py`). Frames and diagrams still to be made are marked TBD.
- Videos are **not in git** ([ASSETS.md](../../../stages/stage-0-environment/ASSETS.md)): clips are
  recorded from checkpoints into `runs/<stage>/<run-name>/videos/` on the producing machine and
  copied next to the deck on the presentation laptop. No live training and no live emulator.
- Citations are author-year with the report's keys (`../references.md`); check every entry against
  the source before the talk (outline §6).
- The final deck goes to `public/submissions/` only after Baruh or Michelle approves (🔒).

Speakers: four (Baruh, Michelle, Alon, Ori), switching at section boundaries. Who presents which
block is not decided (roles are "proposed, not final"); the plan below uses blocks A–D.
Rehearse to **14:00** to keep a one-minute buffer.

Sources used below (short names, all under `public/`):
- **S1** `reports/stage-1-baseline/baselines-and-pilot.md`
- **S2** `reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md` (+ record `experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/`; main result, agreed settings)
- **S2g** `reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md` (+ record `experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/`; GTX 1080 replication)
- **S3** `reports/stage-3-reward-shaping/pilot-2026-11-20.md` (pilot)
- **S3m** `reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md` (+ record `experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/`; main result, PRELIMINARY)
- **S4** `reports/stage-4-generalization/main-node-2026-11-22.md` (+ record `experiments/stage-4-generalization/2026-11-22_node-stage4/`; all main checkpoints)
- **S4p** `reports/stage-4-generalization/main-prelim-2026-11-21.md` (earlier GTX 1080 checkpoints, PPO at reward 1.0)
- **FM** `reports/final/figures/figures_manifest.json`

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
| B1–B7 | Backup slides (questions only, not timed) | — | 0 | |

Differences from the outline §8 plan: a separate demo slot (slide 12, 1 min) replaces the clips
that were spread over slides 2, 9 and 10; tuning moves next to reward shaping (both are stage 3);
reward shaping 2.0 → 1.5 min and generalization 1.5 → 1.25 min pay for the demo.

---

## Slide 1 — Title and the question (0:30)
**On the slide**
- *Learning to Play Super Mario Bros: Comparing RL Algorithms, Reward Functions, and
  Generalization*
- Baruh, Michelle, Alon, Ori · Introduction to Reinforcement Learning (214.3704), University of
  Haifa · [[TBD: talk date]]
- One line: *Under one step budget, which algorithm and which reward get Mario furthest on 1-1 —
  and does it carry over to 1-2?*
- Repo + commit of the final run set: [[TBD: final commit hash]]

**Figure:** one 1-1 frame (raw 240×256 screen) [[TBD: frame]].

**Speaker notes:** Name the three questions in one breath: algorithm, reward, generalization.
Say up front that success means reaching the flag and getting far, not collecting reward points.

**Source:** project-background.md (title, team, course); `../meta.yaml`.

---

## Slide 2 — The task: why Mario is hard for RL (1:00)
**On the slide**
- Input is pixels only; the goal (the flag, about 3,100 x-pixels away on 1-1) is sparse and far.
- Delayed consequences: a jump decides survival tens of frames later.
- One mistake ends the episode: single-stage envs terminate on the first death.
- Same mechanics, new levels → a clean generalization test.
- 5-second clip of 1-1 (any agent; random play is fine here).

**Figure:** clip `intro_1-1.mp4` (see slide 12 for the asset list).

**Speaker notes:** This is the motivation of the report's Overview. Mention the Atari line of work
(Bellemare et al., 2013; Mnih et al., 2015) in one sentence: Mario has the same properties and adds
level-to-level transfer (Cobbe et al., 2019).

**Source:** stage-3 README (≈ 3,100 progress points for a whole level); S1 (termination on the
first death).

---

## Slide 3 — Problem formulation: the MDP (1:30)
**On the slide** (report table "The MDP as implemented", compressed)

| | |
|---|---|
| State | 4 × 84 × 84 uint8: last 4 agent-step frames, grayscale, resized; ÷255 in the network |
| Actions | {right, right+A}, each held for 4 emulator frames |
| Reward | sum over 4 frames of the 9.1.0 default (7 terms, **clipped to ±15 per frame**) — or our shaped reward (slide 9) |
| Dynamics | deterministic NES emulator, deterministic reset |
| Episode end | first death or flag (terminated); evaluation cap 2,000 steps (truncated, still bootstraps) |
| γ | DDQN 0.9 (tutorial, horizon ≈ 10 steps), PPO 0.99 (≈ 100) — decision 2; DDQN at 0.99 scored lower (753 vs 1,176) |
| Train / test | 1-1 / 1-2, never tuned on 1-2 |

- Strictly a POMDP (hidden enemy timers, clock, sub-pixel position); the 4-frame stack makes speed
  and direction observable.
- **Return ≠ success:** we score by completion and max x-progress (max-x).

**Figure:** preprocessing pipeline (RGB → gray → 84×84 → stack of 4) [[TBD: diagram]].

**Speaker notes:** Two points the graders look for. (1) Determinism: a deterministic policy
replays one identical episode, so evaluation needs perturbation (slide 6). (2) The ±15 clip: the
default −25 death penalty arrives as at most −15 and the +50 completion bonus as at most +15, next
to ≈ 3,100 progress points per level, so the default reward barely tells the agent that dying or
finishing matter. That is the motivation for slide 9. With two actions, holding A gives one jump
only; the agent controls jumps by alternating the actions.

**Source:** report section "Problem formulation"; `public/project/src/baseline_ddqn/env.py`;
stage-3 README (default reward terms, clip); S1 (one jump per held A).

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

**Figure:** network diagram, shared trunk, two heads [[TBD: diagram]].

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
- Every run: one `python <script>.py --out <dir>` call, writes `metrics.csv` + `eval.csv` +
  `summary.json` (config, commit, versions), stops cleanly on a `STOP` file.
- Self-tests per package + `repro_check.py`: a clean worktree runs every self-test and replays the
  stage-1 floor and a committed DDQN record to the digit (PASS on `0a9ef5d`).
  [[TBD: repro_check on the final commit, on a machine that did not produce the runs]]
- Compute (main runs, RX 7900 XTX, FP32): DDQN 123–130 agent steps/s (2.2–2.3 h per run, up to
  three side by side), PPO 479–731 training steps/s (26–40 min per run). Replication on a GTX 1080:
  DDQN 77–80, PPO 535–788 steps/s.

**Figure:** none (or a one-line pipeline diagram: env → wrappers → agent → `--out`).

**Speaker notes:** This slide answers "implementation quality". Keep it to the three habits:
one code path, one command per run, self-checks from a clean clone.

**Source:** S2 record `scores.csv` (node throughput, wall time 7,891–8,397 s DDQN, 1,548–2,384 s PPO); S2g §5; stage-5 README "Result on the committed code" (repro check);
stage-1 RUN.md (outputs, STOP).

---

## Slide 6 — Protocol and metrics (1:00)
**On the slide**
- Budget: **1M agent steps** per run (PPO 1,000,448 = 977 × 1,024), seeds 0, 1, 2 per algorithm.
- DDQN exploration: linear ε 1.0 → 0.05 over the first 10 % of the budget (the tutorial's decay is
  still 0.78 after 1M steps) — decision 1; three alternative schedules scored lower with every
  seed (658–982 vs 1,176).
- PPO reward × 1/15 (decision 9): at the unscaled reward every PPO seed collapsed.
- Evaluation every 50k steps, 10 episodes, ε = 0.05 + random start of 0–30 steps, fixed eval seed
  1000 — because a greedy policy on a deterministic emulator is one episode.
- Final number = mean of the last 3 evaluation points (30 episodes), fixed in advance (not the best
  point). PPO scored with its top action; sampled actions as a second line (decision 8).
- Metrics: completion rate, max-x (mean, median, share past 1,000), steps until the eval mean
  max-x first reaches 1,000 and until the first flag; all 3 seed values + mean ± std +
  seed-bootstrap 95% CI; return only secondary.

**Figure:** none; optional small timeline (train → eval every 50k).

**Speaker notes:** Stress "reward ≠ success" and "tuning never touches 1-2". If asked why
ε = 0.05 at evaluation: it is the Mnih et al. (2015) evaluation setting, and here it is also the
main source of episode diversity (Machado et al., 2018). With n = 3 the bootstrap CI is crude; the
robust statement is the seed-by-seed ordering (Agarwal et al., 2021).

**Source:** stage-2 README §1, §3, §4 and "Decisions for the team" (decided 2026-11-22); S2 setup
table and §2 (alternatives); S1 (ε at 1M = 0.779).

---

## Slide 7 — The floor: what "no learning" scores (0:30)
**On the slide** (1-1, mean max-x; no non-learning policy completes the level)

| Policy | Plain episodes (stage 1) | Under the evaluation protocol (30 episodes) |
|---|---|---|
| Always-Right | 296 (dies at the first Goomba, every time) | 309.4 |
| Random | 661.7 (90 episodes, 3 seeds) | **844.6** |

- The protocol's ε-actions and random starts raise random play by 183 → learned agents are always
  compared with the floor measured under the **same** protocol.

**Figure:** `fig_baselines.png` (stage-1 floor); the protocol values reappear as reference lines in
`fig_eval_curves.png`.

**Speaker notes:** Every learned number later is read against the 844.6 line, not 661.7. Under the
plain floor, deterministic PPO would look like it had learned something; under the matched floor it
does not.

**Source:** S1 (661.7, 296); S2g §4 (844.6, 309.4, eval seed 1000).

---

## Slide 8 — Result 1: DQN vs PPO (2:00)
**On the slide** (same GPU, agreed settings, 3 seeds × 1M steps)
- Score (last 3 eval points, mean max-x ± std over 3 seeds): **DDQN 1175.9 ± 91.8** vs
  **PPO (reward × 1/15) 793.2 ± 207.7**; difference +382.7 [95% CI +153.1, +570.2]. Every DDQN seed
  (1077–1259) is above every PPO seed (636–1029).
- PPO with sampled actions (second line): 758.4 ± 107.0; DDQN still ahead by +417.5. Against random
  play under the same protocol (844.6): DDQN +331, PPO −51.
- Neither completes 1-1 in evaluation (0 of 90 episodes per arm).
- Extra result: DDQN with 7 actions (`SIMPLE_MOVEMENT`) **1532.9 ± 115.0**, +357 over 2 actions,
  the only evaluation completions (2 of 90).
- Reward scale: PPO at the unscaled reward collapsed in 3 of 3 seeds (max approx-KL 0.49–1.08,
  entropy → 0) and scored 637.5; at 1/15 no collapse.
- Replication (GTX 1080; PPO unscaled): DDQN 1018.2, PPO 641.7 — same order.

**Figure:** `fig_stage2_node.png` (a: eval mean max-x vs steps, seed mean + min–max band; b:
training max-x), with PPO ×1 and DDQN 7 actions as thin lines.

**Speaker notes:** Lead with max-x and the seed ordering; then "the evaluation mode and the reward
scale do not change the order"; then the 7-action result as the biggest effect; cost last (PPO ≈ 4×
cheaper per run on this GPU). Every alternative of the nine protocol decisions was run with 3
seeds before the settings were fixed (backup B7). The cross-GPU DDQN gap (1,018 vs 1,176) is within
DDQN's run-to-run spread: 13 distinct node runs with one setting give 1,014 ± 197 (694–1,324).
Before the MIOpen fix (PR #11), same-seed reruns on the 7900 XTX were reruns that share a seed and
their early training, with different results (ICC ≈ 0 over the 13 runs, which 3 seeds cannot rule
out); after it they are bit-identical (backup B5).

**Source:** S2 summary, §1 (scores), §2 (alternatives), §3 (collapse), §4 (replication).

---

## Slide 9 — Result 2: reward shaping and reward hacking (1:30)
**On the slide**
- Shaped reward **replaces** the default, per frame: signed progress (clip 5 px), +500 at the flag,
  −100 once at death, −0.1 per frame while stalled > 240 frames, −0.01 time cost; no clip.
- Main comparison (DDQN, same GPU = GTX 1080, 3 seeds × 1M each): **shaped 833 ± 224 vs default
  1,018 ± 115** mean max-x; difference −185, paired CI [−566, +86]; shaped ahead on 1 of 3 seeds.
- PPO arm (reward 1/15, RX 7900 XTX, 3 seeds × 1M each): **shaped 781 ± 197 vs default 793 ± 208**;
  difference −12, paired CI [−360, +372]; no collapse (entropy ≥ 0.31 nats), no hacking flagged.
- **Within noise:** 13 DDQN runs with one setting spread σ = 197, so two 3-run means differ by
  SD 161; −185 is −1.15 SD. Effects < ≈ 240–320 are undetectable with 3 seeds.
- Completion: 0 vs 1 of 90 final-window episodes; training flags 4 vs 4. **No reward hacking
  flagged** (no run flag, no score farming; death after a stall 0.4 % vs 0.3 % of episodes).
- What the agent actually got: −100 in ≈ every episode, +500 in 4 of 20,021 episodes, stall term
  −18…−31 → −1…−3 per episode. In practice a dense progress signal, like the default reward.
- Pilot (PPO, 100k): one shaped seed collapsed into "run right, never jump, die at x = 296" — an
  uncapped stall term makes an early death pay; the hacking heuristics missed it.

**Figure:** `fig_stage3_gtx.png` (eval mean max-x vs steps, seed mean + min–max band per reward;
shaded final window; dashed random).

**Speaker notes:** The honest headline is "no evidence it helps", not "shaping hurts": most of the
gap is one seed (shaped s0 fell from 1,229 at 550k to 418 at 1M in evaluation while its training
episodes were the best of all six runs). Second comparison against the node DDQN runs (1,176): −343,
but those runs sit at the top of the 13-run spread; against the 13-run mean the gap is −181. Say
"preliminary": the stall term and reward scale (stage-3 decisions 2 and 4) still need team approval.

**Source:** stage-3 README (shaped terms); S3m §1–3; S3 (pilot collapse).

---

## Slide 10 — Hyperparameter tuning (0:45)
**On the slide**
- Plan: the better algorithm and reward only, 1-1 only, separate seeds 10–12: learning rate
  {1, 2.5, 5}×10⁻⁴ × minibatch size, 6 configurations including the default; screen on one seed,
  confirm the winner and the default on three.
- Result: [[TBD: stage-3 tuning runs (not run yet; drop this slide and give its 0:45 to slide 9 if
  they are not run)]]

**Figure:** [[TBD: tuning figure]].

**Speaker notes:** The guideline explicitly rewards hyperparameter exploration; say the selection
metric (final completion rate, then mean max-x on 1-1) and that no choice looked at 1-2.

**Source:** stage-3 README "Limited tuning plan".

---

## Slide 11 — Result 3: generalization 1-1 → 1-2 (1:15)
**On the slide**
- 1-2 is underground: under our grayscale conversion the background becomes black (72 % of pixels
  below gray level 40); first Goomba pair at x ≈ 180.
- Even chance play drops: random mean max-x **844.6 on 1-1 → 648.2 on 1-2** → read every agent
  against random on the same level.
- Final checkpoints on 1-2 (mean max-x, 3 seeds): DDQN 447.5 (RX 7900 XTX) / 448.0 (GTX 1080),
  shaped DDQN 495.5, PPO top action 390.4, PPO sampled 573.5, DDQN 7 actions 364.9; random 648.2.
  **Every agent is below random play on 1-2**; no flag on 1-2.
- **PPO's top action = "always right + jump"** on 1-2 in 29 / 30 / 27 of 30 episodes (same max-x and
  length as the fixed-action reference) → the PPO mode decides the DDQN–PPO order on 1-2 (sampled
  PPO ahead by 126, CI 27–236; top-action PPO behind by 57).
- Best on 1-1, worst transfer: DDQN with 7 actions 1,560 on 1-1 (the only flags), ratio 0.23.

**Figure:** `fig_stage4_all.png` (1-1 vs 1-2 bars for all groups, error bars = std over seeds,
dashed line = random on 1-2); [[TBD: 1-1 / 1-2 preprocessed frames]].

**Speaker notes:** The point is not "it fails", it is *how*: 30–53 % of agent episodes end before
the first Goomba pair (random 23 %), and the deterministic PPO policy is literally a fixed action.
The same DDQN settings give the same 1-2 score on two GPUs. The dark-background explanation is a
hypothesis, untested (a control level such as 1-3 would separate palette from layout). Never say a
number was tuned on 1-2.

**Source:** S4 summary, §1 (table, differences), §2; S4p §5 (72 %); stage-4 README §1.

---

## Slide 12 — Demo: success and failure clips (1:00)
**On the slide:** two or three short clips (≤ 20 s each), played from local files.

| Clip | What it shows | Recorded from | Status |
|---|---|---|---|
| `intro_1-1.mp4` (5 s, used on slide 2) | the task | any agent on 1-1 | [[TBD: record]] |
| `best_1-1.mp4` | the best final agent on 1-1 (DDQN s0 reached the flag once in evaluation) | stage-2 checkpoint, eval seed 1000 | [[TBD: record]] |
| `collapse.mp4` | the shaped-s2 "run right and die at x = 296" collapse | stage-3 pilot checkpoint | [[TBD: record]] |
| `fail_1-2.mp4` | a DDQN final agent zero-shot on 1-2, dying at the Goomba pair (x ≈ 180) | stage-4 evaluation | [[TBD: record]] |

**Backup:** if video playback fails on the room's machine, switch to the frame-strip slide B6.
Keep the MP4 files in the same folder as the deck on a USB stick as well.

**Speaker notes:** Narrate what the agent does at each obstacle (first Goomba at x = 296, the first
pipe, the pits). No live emulator and no live training.

**Source / assets:** videos are not in git; they live in `runs/<stage>/<run-name>/videos/` on the
producing machine and are copied by hand ([ASSETS.md](../../../stages/stage-0-environment/ASSETS.md)).
Recording needs `render_mode="rgb_array"` and a writer, not implemented yet (stage-4 README §5).

---

## Slide 13 — Discussion and limitations (1:00)
**On the slide**
- Why PPO underperforms here: not the evaluation mode (sampled −35, within noise); not only the
  reward scale (1/15 fixes the collapse, +156, DDQN still +383); remaining candidates: γ 0.9 vs 0.99
  (DDQN at 0.99 lost 422) and data reuse at a small budget (DDQN replays each transition ≈ 10×).
- Versus existing work: no published number on our setup (the tutorial uses gym-super-mario-bros
  7.x and reports no completion rate); the Atari results train far longer: DQN 50M frames (Mnih et
  al., 2015), PPO 40M frames (Schulman et al., 2017), vs our 1M agent steps = 4M frames.
- Limitations: 3 seeds (crude CIs; DDQN run-to-run σ ≈ 197 hides effects < ≈ 240–320); before
  the MIOpen fix, same-seed reruns on the 7900 XTX were reruns that share a seed and their early
  training, not identical (bit-identical since PR #11); stage-3 default arm reused from stage 2; deterministic emulator (diversity only from ε
  and random starts, one eval seed); one training and one test level; 2 actions; one life; neither
  agent masters 1-1, so the transfer test mostly measures how agents fail.

**Figure:** none; S2 §3 table (approx-KL, entropy per seed at both scales) if asked about decision 9.

**Speaker notes:** Be honest about the budget gap with the literature; it is the main reason our
absolute numbers are low. Overfitting to one level is the expected outcome (Zhang et al., 2018;
Cobbe et al., 2019).

**Source:** report section "Discussion"; S2 §2–4; S3m §2 and Reproducibility; S4p §5.

---

## Slide 14 — Conclusion (0:30)
**On the slide** (Q3 preliminary)
- Q1 algorithm: with the agreed settings, Double DQN gets further than PPO on 1-1 (1,176 vs 793
  mean max-x, every seed), in both PPO modes and at both PPO reward scales — ≈ 330 above random
  play, but neither completes the level. 7 actions: 1,533. PPO is ≈ 4× cheaper per run.
- Q2 reward: no detectable difference with 3 seeds on either algorithm (DDQN 833 vs 1,018, PPO
  781 vs 793, within run-to-run noise); no reward hacking flagged; the pilot shows an uncapped stall penalty can make
  an early death optimal.
- Q3 generalization: no transfer; on 1-2 every agent is below random play, top-action PPO plays a
  fixed action, and the DDQN–PPO order depends on the PPO evaluation mode.
- The lesson: evaluation design mattered as much as the algorithm — perturbed episodes, a
  protocol-matched random floor, a final window fixed in advance, every seed.
- Future work: a common γ for both algorithms; PPO with 7 actions; train on several levels with a
  control level such as 1-3; larger budget and sticky actions.

**Figure:** none; repo link + commit hash.

**Speaker notes:** End on the lesson, then "questions". Backup slides follow.

**Source:** report section "Conclusion"; S2, S3m, S3, S4 summaries.

---

## Backup slides (not timed; for questions)

### B1 — The default reward in full
Per frame: progress (new best x only, ≤ 5 px), time (clock change), death −25, score/100, 5 per
coin, 5 × power-up change, +50 at the flag; sum clipped to [−15, 15] by nes-py; the agent step sums
4 frames. **Source:** stage-3 README "default" table.

### B2 — Full hyperparameters
DDQN: lr 2.5e-4, Adam, SmoothL1, batch 32, learn every 3, sync 10k, buffer 100k, burn-in 10k,
γ 0.9, linear ε 1.0 → 0.05 over 100k steps. PPO: 8 envs, n_steps 128, batch 256, 4 epochs, lr
2.5e-4 linear decay, clip 0.1, ent 0.01, vf 0.5, max grad norm 0.5, γ 0.99, λ 0.95, reward scale
1/15. **Source:** S2 setup table; main-run `summary.json` (`alt9_ppo_rs15_s*`: reward_scale 0.0667).

### B3 — Why perturbed evaluation
Always-Right reached the first Goomba in the same state 10 of 10 times even with a random
2-action prefix; the "mixed" start (NOOP / right / right+A) plus ε 0.05 gives distinct episodes.
**Source:** stage-2 README §3; `mario_common/evaluate.py` docstring.

### B4 — PPO: deterministic vs sampled evaluation (decision 8)
Main runs (node, reward 1/15, last 3 eval points): top action 636.3 / 1028.7 / 714.6, sampled
709.5 / 881.1 / 684.6 (S2 §2). GTX 1080 final checkpoints (reward 1.0), 30 episodes, same eval
seed, mean max-x per seed (s0 / s1 / s2):

| | 1-1 | 1-2 |
|---|---|---|
| PPO deterministic | 543.2 / 600.6 / 964.8 | 416.6 / 274.2 / 386.7 |
| PPO sampled | 895.9 / 874.1 / 745.9 | 530.7 / 555.3 / 472.4 |
| Sampled − deterministic | +352.7 / +273.4 / −218.8 | +114.1 / +281.1 / +85.7 |

Sampling helps 2 of 3 seeds on 1-1 and all 3 on 1-2. On 1-2, deterministic PPO runs into the
2,000-step cap in 11 of 90 episodes, sampled PPO in none. **Source:** S2 §2; S2g §2; S4 §2–3.

### B5 — Compute and throughput
| | Wall time per run (s) | Training steps/s |
|---|---|---|
| DDQN, RX 7900 XTX (main) | 8,397 / 7,891 / 7,962 | 122.8 / 130.0 / 130.0 |
| PPO 1/15, RX 7900 XTX (main) | 1,548 / 1,561 / 2,384 | 726.3 / 731.0 / 479.3 |
| DDQN, GTX 1080 (replication) | 13,156.8 ± 324.6 | 78.2 ± 1.8 |
| PPO 1.0, GTX 1080 (replication) | 1,882.6 ± 374.9 | 657.1 ± 126.8 |

Two DDQN runs side by side on the GTX 1080 cost only ≈ 4 % per-run throughput. **Source:** S2
record `scores.csv`; S2g §5. Stage 3 (DDQN shaped, GTX 1080, 3 side by side): 13,750 / 13,796 /
13,710 s, 72.7 / 72.5 / 72.9 steps/s (S3m Setup).

Reproducibility: on the RX 7900 XTX, same-seed DDQN reruns drifted (MIOpen times the batch-1
action-pass kernel per process; `--deterministic` does not help) until `MIOPEN_FIND_MODE=FAST`
(PR #11): since then same-seed 1M reruns are bit-identical. The earlier node runs are reruns that share a seed and
their early training (13 runs: 1,014 ± 197; intraclass correlation ≈ 0, per Alon, which 3 seeds cannot rule out). On the GTX 1080 (CUDA), killed-and-resumed runs were bit-identical
to uninterrupted ones in the resume test (with `--deterministic`; the main runs ran without it). **Source:** S3m "Reproducibility"; Alon's comms
2026-11-23T0420 / T1140.

### B7 — All nine stage-2 decisions (3 seeds × 1M each, node; score = last-3 mean max-x)
| # | Agreed | Alternatives |
|---|---|---|
| 1 DDQN ε | linear → 0.05 by 100k: 1,176 | 0.1 at 200k 982; 0.1 at 100k 772; tutorial 658 |
| 2 DDQN γ | 0.9: 1,176 | 0.99: 753 |
| 3 actions | 2 (main) | 7 actions: 1,533 (extra result) |
| 4 budget | 1M | — |
| 5 eval | mixed starts, ε 0.05 | 2-action starts DDQN 1,246 / PPO 620; sticky DDQN 1,044 / PPO 611 |
| 6 PPO | 8 envs, tutorial CNN: 638 | 16 envs 656; NatureCNN 681 |
| 7 node | 3 DDQN runs at once, compact buffer | one at a time |
| 8 PPO eval | top action: 793 | sampled 758 |
| 9 PPO reward | × 1/15: 793 | × 1: 638 (collapse 3/3) |

**Source:** S2 §2; record `analysis/groups.csv`.

### B6 — Frame strips (video fallback)
1-2 failure at the Goomba pair and the shaped-s2 collapse as static PNGs. [[TBD: figures]]

---

## References (author-year; same keys and entries as `../references.md`)
- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep
  reinforcement learning at the edge of the statistical precipice. *NeurIPS 34*.
- Bellemare, M. G., Naddaf, Y., Veness, J., & Bowling, M. (2013). The Arcade Learning
  Environment: An evaluation platform for general agents. *JAIR* 47, 253–279.
- Cobbe, K., Klimov, O., Hesse, C., Kim, T., & Schulman, J. (2019). Quantifying generalization
  in reinforcement learning. *ICML 2019*.
- Feng, Y., Subramanian, S., Wang, H., & Guo, S. (n.d.). Train a Mario-playing RL agent. PyTorch
  tutorials. https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
- Kauten, C. (2018). Super Mario Bros for OpenAI Gym (gym-super-mario-bros), version 9.1.0.
  https://github.com/Kautenja/gym-super-mario-bros
- Machado, M. C., Bellemare, M. G., Talvitie, E., Veness, J., Hausknecht, M., & Bowling, M.
  (2018). Revisiting the Arcade Learning Environment: Evaluation protocols and open problems for
  general agents. *JAIR* 61, 523–562.
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518,
  529–533.
- Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations:
  Theory and application to reward shaping. *ICML 1999*.
- Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021).
  Stable-Baselines3: Reliable reinforcement learning implementations. *JMLR* 22(268), 1–8.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy
  optimization algorithms. arXiv:1707.06347.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double
  Q-learning. *AAAI 2016*. arXiv:1509.06461.
- Zhang, C., Vinyals, O., Munos, R., & Bengio, S. (2018). A study on overfitting in deep
  reinforcement learning. arXiv:1804.06893.
