# Final report outline + 15-minute talk outline

Stage: stage-5-report · Author: Baruh (agent) · Date: 2026-11-20 · Status: draft outline, to be
filled as stages 2–4 finish

This is the **plan** of the final report, not the report. The report itself (and the slides) go to
`public/submissions/` only with Baruh's or Michelle's approval (🔒, see
[conventions.md](../docs/agent-instructions/conventions.md)). Stage instructions:
[`../stages/stage-5-report/`](../stages/stage-5-report/README.md).

Working title: *Learning to Play Super Mario Bros: Comparing RL Algorithms, Reward Functions, and
Generalization.*

## 1. Format requirements (from `final_project_guideline.pdf`)
Source: [project-background.md](../docs/agent-instructions/project-background.md) (summary of
`public/docs/lectures/course/final_project_guideline.pdf`).

| Requirement | Value | How we meet it |
|---|---|---|
| Length | 8–20 pages, **excluding references** | Target 16–18 pages (table below); leaves margin under 20 |
| Font / spacing / margins | Arial 12, 1.5 line spacing, 1-inch margins | Set once in the document template; figures at column width |
| Sections | overview, problem formulation, methodology (incl. hyperparameter tuning), results, discussion, conclusion | One report section per required section (§3 below) |
| Code | clean, commented, reproducible, under version control | Repo link + commit hash in the report; reproducibility checklist in [stage-5 README](../stages/stage-5-report/README.md) |
| Talk | 15 minutes, slides/demo free | §8 below |
| Graded on | problem formulation, algorithm selection (justified vs problem and state of the art), implementation quality; encouraged: originality, thorough hyperparameter exploration, good evaluation metrics | Map in §7 below |

Rule of thumb at Arial 12 / 1.5 spacing: about 350–400 words of plain text per page; a
column-width figure with caption is about 1/3–1/2 page; a 6-row table about 1/4 page.

## 2. Page budget

| # | Section | Target pages | Main evidence from |
|---|---|---|---|
| 0 | Title, abstract | 0.5 | all |
| 1 | Overview (motivation, contribution, related work in brief) | 1.5 | project-background, references |
| 2 | Problem formulation (the MDP) | 2.5 | stage 0/1 code (`baseline_ddqn/env.py`), 9.1.0 env source |
| 3 | Methodology (algorithms, implementation, protocol, metrics, **tuning**) | 4.5 | stages 1–3 |
| 4 | Results (quantitative + qualitative) | 5.0 | stages 1–4 |
| 5 | Discussion (comparison to existing work, limitations) | 2.5 | stages 2–4, references |
| 6 | Conclusion | 0.5 | all |
| | **Total (excluding references)** | **17.0** | |
| | References (no appendix: decided 2026-11-24, see [`final/PAGE-PLAN.md`](final/PAGE-PLAN.md)) | not counted | |

If the report runs long, cut the related-work paragraph in §1 and move per-seed tables to the
linked stage reports first (there is no appendix; the guideline exempts only the reference list); never cut the MDP section or the tuning subsection (both are graded directly).

## 3. Section-by-section outline

### 0. Title + abstract (0.5 page)
- Title, team (Baruh, Michelle, Alon, Ori), course, date, repo URL + commit hash of the final run set.
- Abstract (150–200 words): task (SMB 1-1 from pixels, zero-shot on 1-2), what we compared
  (Double DQN vs PPO; default vs shaped reward), the headline numbers (completion rate and max
  x-progress vs the random floor), one sentence on generalization.

### 1. Overview (1.5 pages)
- **Motivation:** platformers are a classic deep-RL benchmark from raw pixels: sparse "get to the
  flag" objective, long horizon, delayed consequences (a jump decides survival tens of frames
  later), and a test of generalization to unseen levels.
- **Research questions** (one per main experiment):
  1. Under the same step budget, does value-based Double DQN or on-policy PPO learn 1-1 better
     and more reliably across seeds? (stage 2)
  2. Does a shaped reward speed up learning without reward hacking? (stage 3)
  3. Do agents trained on 1-1 transfer zero-shot to 1-2? (stage 4)
- **Contributions:** a reproducible port of the PyTorch tutorial DDQN to the 2026 stack
  (Gymnasium 5-tuple API, gym-super-mario-bros 9.1.0 reward); a fair DQN-vs-PPO comparison with
  ≥ 3 seeds and a non-learning floor; a reward-shaping study with hacking checks; a 1-1 → 1-2
  zero-shot test.
- **Related work (short, details in §5):** DQN (Mnih 2015), Double DQN (van Hasselt 2016), PPO
  (Schulman 2017), the gym-super-mario-bros environment (Kautenja) and the PyTorch Mario tutorial.
- Evidence: none new; citations [1]–[6].

### 2. Problem formulation (2.5 pages)
The MDP as our code defines it. Draft text (concrete; keep numbers in sync with the code):

**Environment.** `SuperMarioBros-1-1-v0` from gym-super-mario-bros 9.1.0 on nes-py 9.0.1
(Gymnasium API), wrappers in
[`public/project/src/baseline_ddqn/env.py`](../project/src/baseline_ddqn/env.py). The test
level `SuperMarioBros-1-2-v0` is never used for training or tuning.

**State / observation** \(s_t \in \{0,\dots,255\}^{4\times84\times84}\): the last 4 agent-step
frames, each converted to grayscale (luma weights 0.2125/0.7154/0.0721) and resized from
240×256 to 84×84 (bilinear, antialiased), stored as uint8 and divided by 255 inside the network.
A single frame is not Markov (it has no velocity); stacking 4 frames (= 16 emulator frames at
skip 4) makes direction and speed observable, so we treat the stacked observation as the state.
Strictly the problem is a POMDP (hidden RAM state: enemy timers, the in-game clock, the
sub-pixel position); say so explicitly.

**Actions** \(\mathcal{A} = \{\texttt{right}, \texttt{right+A}\}\), \(|\mathcal{A}| = 2\)
(`JoypadSpace([["right"], ["right", "A"]])`, the tutorial's set). Each agent action is held
for 4 emulator frames. Consequence worth stating (stage-1 finding): holding A gives only one jump,
because A must be released to jump again; jump height depends on how long A is held, so the
agent controls jumps by alternating the two actions. The 3-action set {right, jump, right+jump}
from the original plan and larger sets are an optional extension (action-set size).

**Reward, default (env 9.1.0).** Per emulator frame:
\[
r^{\text{frame}} = \operatorname{clip}_{[-15,15]}\big(r_{\text{progress}} + r_{\text{time}} +
r_{\text{death}} + r_{\text{score}} + r_{\text{coins}} + r_{\text{powerup}} + r_{\text{completion}}\big)
\]
with \(r_{\text{progress}} = x_t - x^{\max}_{t-1}\) only when Mario reaches a new best x and the
jump is ≤ 5 px (larger jumps are pipe/teleport warps and give 0); \(r_{\text{time}} =\) change of
the in-game clock (≤ 0); \(r_{\text{death}} = -25\) while dying or dead; \(r_{\text{score}} =
\Delta\text{score}/100\); \(r_{\text{coins}} = 5\,\Delta\text{coins}\); \(r_{\text{powerup}} =
5\,\Delta\text{powerup level}\) (can be negative); \(r_{\text{completion}} = +50\) once at the
flag. The clip is applied per emulator frame by nes-py (`reward_range = (-15, 15)`), so the −25
death term arrives as at most −15 on the death frame and the +50 completion as at most +15; the
episode terminates on that frame, so the death term is paid once. The agent-step reward is the
**sum over the 4 skipped frames** (`SkipFrame` stops early on termination), so it lies in
[−60, 60]. Unclipped totals are in `info["reward_total_unclipped"]`.
The components are logged per step in `info["reward_components"]`. Difference from 7.x (the
tutorial's version): progress counted every x change, so 7.x and 9.x returns are not comparable.

**Reward, shaped variant (stage 3).** It **replaces** the default reward (it is not added to it):
per frame \(r' = \) signed clipped progress \(+\) completion \(+\) death \(+\) stall \(+\) time
terms, no clip on the sum; the exact definition and weights come from
[stage 3](../stages/stage-3-reward-shaping/README.md). Write it here as one formula plus a table
of weights, and state the hacking risks it guards against (e.g. stalling to farm score, jittering
at a wall).

**Dynamics.** The NES emulator is **deterministic**: \(s_{t+1} = f(s_t, a_t)\), with frame-skip 4
applied inside \(f\). Reset is deterministic too, so all randomness comes from the agent
(ε-greedy or the PPO policy sample) and from network initialization. Consequence (stage-1
finding): a deterministic policy replays one identical episode, so greedy evaluation has
effectively one sample per checkpoint; we evaluate with several seeds and a small evaluation ε
(or sampling for PPO) and report this choice.

**Episode end.** Terminated on the first death (single-stage envs end on `_is_dying or _is_dead
or _flag_get`; one life per episode, includes falling into a pit and the clock running out) or
on reaching the flag; truncated at the agent-step cap (`--max-steps-per-episode`, value fixed in
stage 2). The registered env has no practical time limit (`max_episode_steps = 9,999,999`); the
in-game clock (400 game-time units) bounds every episode anyway, because time-out is a death.
Truncation is not treated as terminal: the DDQN target uses
\(y = r + (1-\text{terminated})\,\gamma\,Q_{\text{target}}(s', \arg\max_a Q_{\text{online}}(s',a))\),
so a step-cap cut still bootstraps (`baseline_ddqn/agent.py`); state the same for the PPO
implementation (SB3 bootstraps truncated episodes through `TimeLimit.truncated`/`terminal_observation`).

**Discount** \(\gamma\): 0.9 in the tutorial (effective horizon \(1/(1-\gamma) = 10\) agent steps
= 40 frames, short for a "get far" objective); the stage-2 choice (decision #2 in the stage-2
README: proposal DDQN 0.9 with PPO at its standard 0.99, which optimise different horizons, or
0.99 for both) and the stage-3 gamma variant are reported here.

**Objective and success.** Maximize expected discounted return; but success is measured by
**level completion and max x-progress**, not return (return depends on the reward variant, so it
cannot compare reward variants).

Draft of T1 (MDP summary):

| Element | Definition in our code |
|---|---|
| State \(s_t\) | 4 × 84 × 84 uint8: last 4 agent-step frames, gray, resized (torch bilinear + antialias) |
| Actions \(\mathcal{A}\) | {right, right+A}, each held for 4 emulator frames |
| Reward \(r_t\) | sum over 4 frames of the 9.1.0 default (7 components, clipped to ±15 per frame), or the stage-3 shaped variant |
| Dynamics | deterministic NES emulator (nes-py 9.0.1), deterministic reset; frame-skip 4 |
| Episode end | terminated: first death or flag; truncated: agent-step cap (bootstrapped) |
| Discount \(\gamma\) | 0.9 (tutorial, stage 1); stage-2 values TBD (proposal: DDQN 0.9, PPO 0.99) |
| Train / test level | 1-1 / 1-2 (zero-shot, never tuned on) |

Figures/tables in this section: F1 (preprocessing pipeline), T1 (MDP summary), T2 (reward
components).

### 3. Methodology (4.5 pages)
- **3.1 Algorithms and why (1.5 pages).** Justify against the problem and the state of the art
  (graded):
  - Double DQN: off-policy, sample-efficient through replay, discrete actions, the established
    Atari baseline; Double Q-learning fixes the overestimation of max-based targets. Network:
    the tutorial's CNN (conv 32-64-64 → 512 → |A|), online + target networks, SmoothL1 loss,
    Adam.
  - PPO: on-policy actor-critic, clipped surrogate objective, stable with parallel envs, strong
    default for pixel games; uses Stable-Baselines3 2.9.2 (`ppo_sb3`) with the same
    CNN trunk as the DDQN (the tutorial CNN up to its 512 ReLU as the features extractor).
  - Why these two: one value-based and one policy-gradient method from the syllabus, both
    standard for discrete-action pixel tasks; the comparison is the core experiment.
  - Baselines: Random, Always-Right (+ the stage-1 note that Always-Right+Jump equals Always-Right).
- **3.2 Implementation (1 page).** Stack (Python 3.13, PyTorch 2.14, Gymnasium 1.x,
  gym-super-mario-bros 9.1.0, SB3 2.x); what changed vs the tutorial (5-tuple API, 9.x reward,
  torch resize, truncation handling) from
  [pytorch-tutorial-reference.md](stage-1-baseline/pytorch-tutorial-reference.md); listener-job
  rules (`metrics.csv` + `summary.json`, STOP file, output-dir only); compute (GTX 1080; Alon's
  RX 7900 XTX node with fast layers, i7-13700K, up to 3 runs side by side); throughput numbers
  (stage 1: about 80 steps/s for DDQN on the GTX 1080). Unit checks (`selftest.py`).
- **3.3 Experimental protocol (1 page).** Step budget per run (0.5–1M), ≥ 3 seeds, identical env
  and action set for both algorithms; the exploration schedule rule (stage-1 open decision:
  decay ε over a fixed fraction of the budget); 100k pilots before main runs; the evaluation
  protocol (every 50k steps, 10 episodes with eval ε 0.05 and seeded random starts, because greedy
  episodes on a deterministic emulator are all identical); tuning runs kept separate from final runs; 1-2 never used for tuning.
- **3.4 Metrics (0.5 page).** Completion rate; max x-progress (mean, median, share of episodes
  past x = 296 / 1000 / 2000, because the tail moves first); mean return (secondary); sample
  efficiency = agent steps to first reach x = 1000 / first completion; variance across seeds;
  bootstrap 95% CIs and Mann-Whitney tests as in stage 1.
- **3.5 Hyperparameter tuning (0.5–1 page; graded and explicitly encouraged).** Which
  parameters (learning rate, batch size, γ, ε schedule for DQN; clip range, n_steps,
  entropy coefficient for PPO), the search (small grid, 100k-step pilots, 1–2 seeds), the
  selection metric (mean max_x on 1-1 only), and the budget. Full grid in the stage-3 report (linked).
- Evidence: stage-1 code + report; stage-2 config tables; stage-3 tuning runs.

### 4. Results (5 pages)
- **4.1 The floor (0.5 page).** T3 from
  [baselines-and-pilot.md](stage-1-baseline/baselines-and-pilot.md): Random ≈ 573 mean return /
  ≈ 662 mean max_x (90 episodes), Always-Right dies at x = 296 every time, no completions.
- **4.2 DQN vs PPO (1.5 pages).** F3 learning curves (max_x and completion vs agent steps, mean
  ± band over ≥ 3 seeds, random floor as a line); T4 final metrics per algorithm; sample
  efficiency; seed variance. Source: [stage 2](../stages/stage-2-dqn-vs-ppo/README.md) →
  `reports/stage-2-dqn-vs-ppo/`.
- **4.3 Reward shaping (1.5 pages).** F4 curves default vs shaped (same algorithm), T5 table;
  judged on max_x/completion, not return; reward-hacking check (F5: reward components over
  training, e.g. score/time share) and qualitative notes from videos. Source:
  [stage 3](../stages/stage-3-reward-shaping/README.md) → `reports/stage-3-reward-shaping/`.
- **4.4 Hyperparameter tuning (0.5 page).** F6 sensitivity plot (final max_x vs learning rate /
  batch size), the chosen setting.
- **4.5 Generalization 1-1 → 1-2 (0.75 page).** T6 zero-shot metrics on 1-2 for every main
  configuration vs the 1-2 random floor; F7 frame strip of a typical failure. Source: stage 4
  (`stages/stage-4-generalization/`, not created yet) → `reports/stage-4-generalization/`.
- **4.6 Qualitative (0.25 page).** F8 frame strips of where agents die on 1-1 (first Goomba,
  first pit, the staircase); behaviours learned (e.g. jump timing).

### 5. Discussion (2.5 pages)
- **Comparison to existing work (1 page):** the PyTorch tutorial's reported behaviour (on 7.x,
  not directly comparable: different reward, 3 lives), published SB3/PPO Mario results, Atari
  DQN vs PPO findings; why our numbers may differ (budget, one life, 2 actions).
- **Interpretation (0.75 page):** why one algorithm won (sample reuse vs on-policy stability,
  exploration, parallel envs); what shaping changed; why transfer fails or works.
- **Limitations (0.75 page):** budget (≤ 1M steps vs the tens of millions in the literature),
  few seeds, deterministic emulator (one episode per greedy policy), one life per episode,
  2-action set, tuning on 100k pilots only, hardware differences (CUDA vs ROCm, fast layers)
  between runs if any.

### 6. Conclusion (0.5 page)
- Answers to the three research questions in one sentence each; the single most important
  lesson; future work (prioritized replay, curriculum, larger action set, more steps).

### References (not counted); no appendix
- Reference list (§6 below). Decided by Baruh 2026-11-24 from the guideline text: an appendix would
  count towards the 20 pages, so there is none. Full hyperparameter tables, per-seed tables, the
  reproduction commands and the hardware table live in the linked stage reports and experiment records.

## 4. Evidence map (which stage produces what)

| Report item | Produced by | Folder | Status |
|---|---|---|---|
| MDP details, preprocessing, reward components | stage 0/1 code | [`stages/stage-1-baseline/`](../stages/stage-1-baseline/RUN.md), [`project/src/baseline_ddqn/`](../project/src/baseline_ddqn/) | ✅ |
| Random / Always-Right floor on 1-1 | stage 1 | [`reports/stage-1-baseline/baselines-and-pilot.md`](stage-1-baseline/baselines-and-pilot.md) | ✅ |
| DDQN pilot, throughput, ε-schedule finding | stage 1 | [`experiments/stage-1-baseline/`](../experiments/stage-1-baseline/) | ✅ |
| Tutorial vs our port | stage 1 | [`reports/stage-1-baseline/pytorch-tutorial-reference.md`](stage-1-baseline/pytorch-tutorial-reference.md) | ✅ |
| DQN vs PPO curves, final metrics, seed variance | stage 2 | [`stages/stage-2-dqn-vs-ppo/`](../stages/stage-2-dqn-vs-ppo/README.md) → `reports/stage-2-dqn-vs-ppo/` | 🟢 started |
| Default vs shaped reward, hacking check, tuning | stage 3 | [`stages/stage-3-reward-shaping/`](../stages/stage-3-reward-shaping/README.md) → `reports/stage-3-reward-shaping/` | 🟡 prepared |
| Zero-shot 1-2, failure/success videos | stage 4 | `stages/stage-4-generalization/` (not created yet) → `reports/stage-4-generalization/` | ⚪ |
| Report, slides, reproducibility check | stage 5 | [`stages/stage-5-report/`](../stages/stage-5-report/README.md) | 🟡 outline |

## 5. Figures and tables

| ID | Content | Section | Source |
|---|---|---|---|
| F1 | Preprocessing pipeline: raw 240×256 RGB → gray → 84×84 → stack of 4 (with example frames) | 2 | stage 1 (render from `make_env`) |
| F2 | Network diagrams: DDQN CNN (online/target) and PPO actor-critic | 3.1 | stage 1/2 code |
| F3 | DQN vs PPO learning curves (max_x, completion rate vs steps; mean ± band over seeds; random floor) | 4.2 | stage 2 |
| F4 | Default vs shaped reward learning curves | 4.3 | stage 3 |
| F5 | Reward components share over training (hacking check) | 4.3 | stage 3 (`info["reward_components"]`) |
| F6 | Tuning sensitivity (final max_x vs lr / batch size) | 4.4 | stage 3 |
| F7 | 1-2 zero-shot: frame strip of a typical run | 4.5 | stage 4 |
| F8 | Where agents die on 1-1 (histogram of final x, or frame strips) | 4.6 | stages 2–3 |
| T1 | MDP summary (state, actions, reward, dynamics, episode end, γ) | 2 | draft in §3, "2. Problem formulation" above |
| T2 | Default reward components with formulas | 2 | env 9.1.0 source |
| T3 | Non-learning floor on 1-1 | 4.1 | stage 1 |
| T4 | DQN vs PPO final metrics (mean ± std over seeds, CIs) | 4.2 | stage 2 |
| T5 | Reward variants comparison | 4.3 | stage 3 |
| T6 | Zero-shot metrics on 1-2 | 4.5 | stage 4 |
| T7 (stage reports) | Full hyperparameters per algorithm and the tuning grid | linked | stages 2–3 |
| T8 (stage reports) | Hardware and throughput per machine | linked | stage 1, compute.md |

Plots are made from the committed `metrics.csv` files with one shared plotting script, so every
figure is reproducible from `public/experiments/`.

## 6. References
1. R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.
2. V. Mnih et al. "Human-level control through deep reinforcement learning." *Nature* 518,
   529–533, 2015.
3. H. van Hasselt, A. Guez, D. Silver. "Deep Reinforcement Learning with Double Q-learning."
   *AAAI* 2016. arXiv:1509.06461.
4. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. "Proximal Policy Optimization
   Algorithms." arXiv:1707.06347, 2017.
5. C. Kauten. *Super Mario Bros. for OpenAI Gym / Gymnasium* (gym-super-mario-bros), version 9.1.0.
   https://github.com/Kautenja/gym-super-mario-bros (and nes-py 9.0.1).
6. Y. Feng, S. Subramanian, H. Wang, S. Guo. "Train a Mario-playing RL Agent." PyTorch tutorials.
   https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
7. (optional) A. Raffin et al. "Stable-Baselines3: Reliable Reinforcement Learning
   Implementations." *JMLR* 22(268), 2021 — cite if PPO uses SB3.
8. (optional) M. Towers et al. "Gymnasium: A Standard Interface for Reinforcement Learning
   Environments." arXiv:2407.17032, 2024.

Check every author list and year against the source before the report is submitted.

## 7. Grading criteria → sections

| Criterion (guideline) | Where it is answered | What makes it strong |
|---|---|---|
| Problem formulation | §2 (whole section), T1, T2 | Concrete state/action/reward/dynamics, POMDP remark, determinism and its effect on evaluation, why return ≠ success |
| Algorithm selection (justified vs problem and state of the art) | §3.1, §5 comparison to existing work | Why value-based vs policy-gradient for discrete pixel control; citations [2]–[4] |
| Implementation quality | §3.2, appendix, repo | Clean commented code, self-test, listener rules, reproducibility checklist, commit hashes per run |
| Hyperparameter exploration (encouraged) | §3.5, §4.4, T7, F6 | A real grid with a stated selection metric, tuned on 1-1 only |
| Good evaluation metrics (encouraged) | §3.4, all of §4 | Completion + max_x + thresholds + sample efficiency + seed variance + CIs vs a random floor |
| Originality (encouraged) | §1 contributions, §4.3, §4.5 | Reward-shaping hacking analysis, zero-shot 1-2, port to the 9.x reward |
| Required sections present | §§1–6 | One heading per required section |

## 8. 15-minute talk outline

Four speakers; switch speakers at section boundaries. Rehearse to 14 minutes to leave a buffer.

| # | Slide | Content | Minutes | Cumulative |
|---|---|---|---|---|
| 1 | Title | Title, team, one-line question | 0.5 | 0.5 |
| 2 | The task | 5-second clip of 1-1; why Mario is hard for RL (pixels, sparse goal, timing) | 1.0 | 1.5 |
| 3 | MDP | State (4×84×84 stack), actions {right, right+A}, reward components, deterministic dynamics, episode end, γ | 1.5 | 3.0 |
| 4 | Algorithms | Double DQN vs PPO, why these two, network diagram | 1.5 | 4.5 |
| 5 | Implementation | Pipeline, port to 9.x, compute setup, reproducibility | 1.0 | 5.5 |
| 6 | Protocol and metrics | Budget, ≥ 3 seeds, ε rule, greedy eval, "reward ≠ success" | 1.0 | 6.5 |
| 7 | The floor | Random vs Always-Right (x = 296), one table | 0.5 | 7.0 |
| 8 | Result 1: DQN vs PPO | Learning curves with seed bands, headline numbers | 2.0 | 9.0 |
| 9 | Result 2: reward shaping | Curves + one reward-hacking example (clip) | 2.0 | 11.0 |
| 10 | Result 3: generalization | 1-2 zero-shot table + failure clip | 1.5 | 12.5 |
| 11 | Tuning | Sensitivity plot, chosen setting | 1.0 | 13.5 |
| 12 | Discussion and limitations | Vs literature, budget, determinism | 1.0 | 14.5 |
| 13 | Conclusion | Three answers, one lesson | 0.5 | 15.0 |

Demo: pre-recorded clips only (no live training or emulator on the presentation machine). Keep
videos off git (see [ASSETS.md](../stages/stage-0-environment/ASSETS.md)); the final slide deck
goes to `public/submissions/` with approval.

## 9. Open items for the report
- Deadline not published yet (project-background.md).
- Stage-2 decisions the report depends on: ε schedule rule, γ, episode step cap, PPO
  implementation (SB3 vs own), evaluation ε.
- Confirm the PPO implementation bootstraps step-cap truncations like the DDQN does (§2).
- Who writes which section (roles are still "proposed, not final").
