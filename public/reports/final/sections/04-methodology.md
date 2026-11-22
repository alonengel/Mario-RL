# Methodology {#sec:method}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, condensed and updated to the
as-run configs 2026-11-21. Sources: public/stages/stage-2-dqn-vs-ppo/README.md (protocol),
public/stages/stage-3-reward-shaping/README.md (tuning plan), public/stages/stage-4-generalization/README.md,
public/docs/agent-instructions/compute.md, reports/stage-1-baseline/*.md, and the summary.json of
runs/stage-2-dqn-vs-ppo/main-gtx1080/{ppo,ddqn}_default_1-1_s{0,1,2} (outside the repo; all six
finished, numbers also in reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md section 5).
Coherence pass 2026-11-22. -->

## Environment pipeline {#sec:pipeline}
Agents and baselines build every environment with one function, `baseline_ddqn.env.make_env`:
`SuperMarioBros-1-1-v0` → `JoypadSpace` (2 actions) → [`ShapedReward`, shaped runs only] →
`SkipFrame(4)` → grayscale → 84×84 torch resize → `FrameStack(4)` → uint8 (4, 84, 84). The
shaping wrapper sees every frame; with the default reward the outputs are bit-identical to the
unshaped code.

## Algorithms {#sec:ddqn}
**Double DQN** is our port of the tutorial agent. Online and target networks are the Nature CNN
(conv 8×8/4, 32 → 4×4/2, 64 → 3×3/1, 64 → 512 → 2; 1,685,154 parameters), trained with the
target of @sec:bg-ddqn, a SmoothL1 loss and Adam [@kingma2015]. Unlike the tutorial, truncations
bootstrap, the replay buffer stores uint8 frames, and all randomness is seeded. We replaced its
exploration schedule, which would leave a 1M-step run mostly random (@sec:bg-mario), with a linear
decay over the first 10% of the budget, as in SB3's DQN [[TBD: team approval of decisions 1–2]].
<!-- src: reports/stage-1-baseline/pytorch-tutorial-reference.md (parameters); ddqn_default_1-1_s0/summary.json (config.agent) -->

**PPO** uses Stable-Baselines3 2.9.2 [@raffin2021] with the RL Zoo Atari settings [@raffin2020].
Its features extractor is the same CNN body, with policy and value heads directly on the 512-unit
layer (1,685,667 parameters), and it steps 8 environments in parallel. @tbl:hp lists both configurations.
<!-- src: ppo_default_1-1_s0/summary.json (config.ppo.n_params) -->

Table: Hyperparameters of the main runs (from `summary.json`). {#tbl:hp}

| DDQN | Value | PPO | Value |
|---|---|---|---|
| learning rate | 2.5×10⁻⁴ | learning rate | 2.5×10⁻⁴, linear decay to 0 |
| batch | 32 | rollout; minibatch; epochs | 8 × 128; 256; 4 |
| update period; target sync | every 3 steps; 10k steps | clip range | 0.1 |
| replay buffer; burn-in | 100k; 10k steps | entropy; value coef.; grad clip | 0.01; 0.5; 0.5 |
| $\varepsilon$ | 1.0 → 0.05 over 100k steps | GAE $\lambda$ | 0.95 |
| $\gamma$ | 0.9 | $\gamma$ | 0.99 |

PPO uses the unscaled reward that DDQN sees (decision 9). A 100k-step pilot was unstable at this
scale (approx-KL 0.52, entropy collapsing within two updates), but a 1/15 scale did not evaluate
better; @sec:res-stage2 reports the same instability in the main runs [[TBD: team decision 9]].
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (PPO pilot findings) -->

## Fairness rules {#sec:fairness}
Both algorithms share the budget unit (agent steps; PPO counts steps summed over its
environments) and budget (1M), seeds 0–2, the level, reward, actions and `make_env`, the CNN body,
FP32 and Adam, and the evaluator. Each keeps its own standard hyperparameters and initialisation:
we compare the algorithms "as commonly configured", not tuned to the limit, and nothing changes
between seeds or after results are seen. The baselines, **Random** and **Always-Right**, use the
same environment and evaluator.

## Evaluation protocol and metrics {#sec:eval}
Because a deterministic policy replays one episode (@sec:dynamics), the evaluator perturbs every
episode: a **random start** of 0–30 steps from {NOOP, right, right+A}, then **$\varepsilon$ =
0.05** [@mnih2015]. Both depend only on (evaluation seed, episode), so episode *i* is perturbed
identically for every checkpoint and algorithm, which pairs the comparisons (@tbl:eval). Sticky
actions [@machado2018] are not implemented.

Table: Evaluation settings. {#tbl:eval}

| Setting | Value |
|---|---|
| When; episodes | every 50k steps and at the end; 10 episodes, cap 2,000 steps, seed 1000 |
| Policy | DDQN greedy (argmax $Q_\theta$); PPO deterministic (argmax $\pi_\theta$) |
| Final number | mean over the **last 3** points (30 episodes), fixed in advance |
| Final checkpoints | 30 episodes on 1-1 and on 1-2, same seed; PPO **also sampled**; plus the baselines |

Taking the best point instead would tune on the evaluation. PPO is trained with sampled actions,
so its evaluation mode matters (decision 8; a pilot checkpoint scored about twice as far when
sampled). We therefore report PPO in both modes [[TBD: team decision 8]].
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (decision 8, pilot re-evaluation) -->

**Metrics.** Success is the completion rate and max-x (mean, median, share past x = 296, 1,000
and 2,000); return is secondary. Sample efficiency is the steps until the evaluation mean max-x
first reaches 1,000 and until the first flag, censored at the budget. All three seed values are
reported with mean ± sample standard deviation and a seed-bootstrap 95% CI of the mean
(B = 20,000) [@agarwal2021]; with n = 3 such an interval cannot be wider than the seed range, so
the seed-by-seed ordering is the more robust statement. The generalization gap
max-x(1-1) − max-x(1-2) is shown next to the baselines' gap. Reward-hacking flags (stalling,
clock-outs, jump spam, score farming, return rising while max-x is flat) are heuristics that
point to curves and videos.

## Compute {#sec:compute}
The emulator runs on the CPU at about 1,300 steps/s per environment, so both algorithms are
environment-bound. All stage-2 runs used an **NVIDIA GTX 1080** in FP32 (AMP is slower without
tensor cores): PPO trained at 535–788 agent steps/s (25–38 minutes per run), DDQN at
77.1–80.2 steps/s (3.6–3.7 hours; seeds 1 and 2 ran side by side). For later stages on the
team's AMD RX 7900 XTX (ROCm), a teammate's **BlockConv** rewrite of the strided convolutions
(same function and weights) raises DQN updates from about 160 to 780 per second; runs with and
without it are never mixed in one comparison [[TBD: compute log for stages 3–4]].
<!-- src: compute.md (1,332 / 1,297 env steps/s; AMP; BlockConv 160 -> 780 upd/s at batch 32);
main-gtx1080 summary.json totals: PPO train_steps_per_s 535.1 / 647.9 / 788.2, wall 2,270.9 /
1,854.3 / 1,522.7 s; DDQN train_steps_per_s 80.2 / 77.2 / 77.1, wall 12,783.1 / 13,318.9 / 13,368.5 s -->

## Hyperparameter tuning {#sec:tuning}
Tuning follows the main comparison and is kept apart from it: the better algorithm and reward
variant, on 1-1 only. The grid is learning rate {1, 2.5, 5}×10⁻⁴ × minibatch {128, 256} (PPO) or
{32, 64} (DDQN), six configurations including the default. A screen runs each once (seed 10) at
the full budget, ranked by final completion rate, then mean max-x. Because one seed can select
noise, the winner and the default are confirmed on seeds 10–12. Tuning never uses the
main-comparison seeds or 1-2 [[TBD: grid approval and results]].
<!-- src: stages/stage-3-reward-shaping/README.md "Limited tuning plan" -->

## Reproducibility {#sec:repro}
Every script is one `python <file>` call that writes only under `--out` (`metrics.csv`,
`eval.csv`, and a `summary.json` with config, git commit, versions and device), stops cleanly on
a `STOP` file and has a self-test. The stage-1 floor reproduces to the digit from a clean
checkout. Final commit: [[TBD: commit hash of the final run set]].
<!-- src: stages/stage-5-report/README.md "Result on the committed code" (floor-replay PASS) -->
