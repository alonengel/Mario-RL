# Methodology {#sec:method}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, condensed and updated to the
as-run configs 2026-11-21. Sources: public/stages/stage-2-dqn-vs-ppo/README.md (protocol),
public/stages/stage-3-reward-shaping/README.md (tuning plan), public/stages/stage-4-generalization/README.md,
public/docs/agent-instructions/compute.md, reports/stage-1-baseline/*.md, and the summary.json of
runs/stage-2-dqn-vs-ppo/main-gtx1080/{ppo,ddqn}_default_1-1_s{0,1,2} (outside the repo; all six
finished, numbers also in reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md section 5).
Coherence pass 2026-11-22. Updated 2026-11-22 to the agreed stage-2 decisions and the node main runs:
experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/ (summary.json of stage2_ddqn_s0-2 and
alt9_ppo_rs15_s0-2 in alon/compute/results/to-baruh/). -->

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
decay over the first 10% of the budget, as in SB3's DQN (decision 1). Three alternative schedules
and $\gamma$ = 0.99 (decision 2) scored lower with every seed (@tbl:alts).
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
| reward | default, unscaled | reward | default × 1/15 |

PPO's reward is scaled by 1/15 (decision 9): at the unscaled reward, which DDQN sees, every PPO
seed collapsed early (@sec:res-stage2). The scale plays the role for PPO's value loss that the
Huber loss plays for DDQN; max-x does not depend on it. The unscaled runs are kept as an ablation.
<!-- src: stages/stage-2-dqn-vs-ppo/README.md decision 9; reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 3;
alt9_ppo_rs15_s*/summary.json config.run.reward_scale = 0.0667 -->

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
actions [@machado2018] (p = 0.25) were tested on saved checkpoints as a robustness line only
(decision 5, @tbl:alts).

Table: Evaluation settings. {#tbl:eval}

| Setting | Value |
|---|---|
| When; episodes | every 50k steps and at the end; 10 episodes, cap 2,000 steps, seed 1000 |
| Policy | DDQN greedy (argmax $Q_\theta$); PPO top action (argmax $\pi_\theta$); PPO sampled as a second line |
| Final number | mean over the **last 3** points (30 episodes), fixed in advance |
| Stage 4 | final checkpoints, 30 episodes on 1-1 and on 1-2, same seed; PPO **also sampled**; plus the baselines |

Taking the best point instead would tune on the evaluation. PPO's score uses its top action, like
DDQN's greedy policy, and sampled actions are reported next to it (decision 8).
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (decision 8, decided 2026-11-22) -->

**Metrics.** Success is the completion rate and max-x (mean, median, share past x = 296, 1,000
and 2,000); return is secondary. Sample efficiency is the steps until the evaluation mean max-x
first reaches 1,000 and until the first flag, censored at the budget. All three seed values are
reported with mean ± sample standard deviation and a seed-bootstrap 95% CI of the mean
(B = 10,000) [@agarwal2021]; with n = 3 such an interval cannot be wider than the seed range, so
the seed-by-seed ordering is the more robust statement. Transfer is read as the ratio
max-x(1-2) / max-x(1-1) together with the difference to random play on 1-2. Reward-hacking flags (stalling,
clock-outs, jump spam, score farming, return rising while max-x is flat) are heuristics that
point to curves and videos.

## Compute {#sec:compute}
The emulator runs on the CPU at about 1,300 steps/s per environment, so both algorithms are
environment-bound. The stage-2 runs used one **AMD RX 7900 XTX** (ROCm, FP32) with a rewrite of the
strided convolutions (same function, about 5× faster updates): PPO at 479–731 agent steps/s, DDQN at
123–130, up to three DDQN runs side by side. The replication
used an **NVIDIA GTX 1080** (PPO 535–788, DDQN 77.1–80.2 steps/s), as did the stage-3 shaped runs
(three side by side, 72.5–72.9 steps/s, about 3.8 h each). Stage 4 evaluated the node checkpoints on the
node and the shaped ones on the GTX 1080 (about 10 and 16 minutes); the GTX default checkpoints were
evaluated on CPU, which gives the same episodes as CUDA. Runs on different GPUs are never mixed in one
comparison; @sec:res-shaping uses the other GPU only as a labelled second comparison.
<!-- src: node: experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/scores.csv train_steps_per_s
(DDQN 122.8 / 130.0 / 130.0; PPO 1/15 726.3 / 731.0 / 479.3), summary.json config fast_layers = true;
compact buffer: alon/comms/to-baruh/2026-11-22T1900_re-status-review-and-node-runs.md point 1.
compute.md (1,332 / 1,297 env steps/s; AMP; BlockConv 160 -> 780 upd/s at batch 32);
main-gtx1080 summary.json totals: PPO train_steps_per_s 535.1 / 647.9 / 788.2, wall 2,270.9 /
1,854.3 / 1,522.7 s; DDQN train_steps_per_s 80.2 / 77.2 / 77.1, wall 12,783.1 / 13,318.9 / 13,368.5 s.
Stage 3: experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080 README (wall 13,750 / 13,796 / 13,710 s,
72.7 / 72.5 / 72.9 steps/s). Stage 4: node jobs 23:32-23:42 (Alon's message 2026-11-22T2345);
GTX 16:13:33-16:29:52 UTC (stage-3 record) -->

## Hyperparameter tuning {#sec:tuning}
Tuning is kept apart from the main comparison: the better algorithm and reward, 1-1 only,
learning rate {1, 2.5, 5}×10⁻⁴ × minibatch {32, 64} (DDQN). A one-seed screen (seed 10) at the
full budget is followed by confirming the winner and the default on seeds 10–12; tuning never uses
the main seeds or 1-2. [[TBD: tuning grid not run yet; approval and results]]
<!-- src: stages/stage-3-reward-shaping/README.md "Limited tuning plan" -->

## Reproducibility {#sec:repro}
Every script is one `python <file>` call that writes only under `--out` (`metrics.csv`,
`eval.csv`, and a `summary.json` with config, git commit, versions and device), stops cleanly on
a `STOP` file and has a self-test. The stage-1 floor reproduces to the digit from a clean
checkout. On the GTX 1080 (CUDA), runs that were hard-killed and resumed were bit-identical to
uninterrupted runs in our resume test (with `--deterministic`; the main runs ran without it, so
bit identity between them is not claimed), and the evaluator gives identical episodes on CUDA and CPU.

**Seeds on the RX 7900 XTX.** There, same-seed DDQN reruns drifted apart, even with
`--deterministic`, although training itself was bit-exact. MIOpen picks the kernel for the batch-1
action pass by timing, anew in each process; Q-values then differ by up to 1.4×10⁻⁴, and a run splits
at the first near-tie between the two actions. With `MIOPEN_FIND_MODE=FAST` (now in the code),
same-seed 1M-step reruns are bit-identical. The earlier runs are therefore independent samples:
13 distinct DDQN runs with the agreed settings give 1013.8 ± 197.0 (693.9–1324.4), our measure of
DDQN's run-to-run noise. Final commit: [[TBD: commit hash of the final run set]].
<!-- src: stages/stage-5-report/README.md "Result on the committed code" (floor-replay PASS);
stages/stage-0-environment/RUNNING.md section 2 (resume_check.py PASS, CUDA with --deterministic, PR #7);
stage-3 record (CUDA vs CPU re-eval of default s0 identical, 970.53 / 429.27);
Alon, comms 2026-11-23T0420 (drift, cause, 1.4e-4) and 2026-11-23T1140 (fix, PR #11, three bit-identical
1M pairs); 13 runs: reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md section 2 -->
