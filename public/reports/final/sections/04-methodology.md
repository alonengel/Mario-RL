# Methodology {#sec:method}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, updated to the as-run configs and
the agreed stage-2 decisions 2026-11-22. Tightened 2026-11-24 under PAGE-PLAN.md (no appendix: compute
details, the evaluation table and the reproducibility detail now live only in the linked stage reports
and experiment records). Sources: public/stages/stage-2-dqn-vs-ppo/README.md (protocol),
public/stages/stage-3-reward-shaping/README.md (tuning plan), public/docs/agent-instructions/compute.md,
experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/ (summary.json of stage2_ddqn_s0-2 and
alt9_ppo_rs15_s0-2 in alon/compute/results/to-baruh/). -->

## Environment pipeline {#sec:pipeline}
Agents and baselines build every environment with one function, `baseline_ddqn.env.make_env`:
`SuperMarioBros-1-1-v0` → `JoypadSpace` (2 actions) → [`ShapedReward`, shaped runs only] →
`SkipFrame(4)` → grayscale → 84×84 resize → `FrameStack(4)` → uint8 (4, 84, 84). With the default
reward the outputs are bit-identical to the unshaped code.

## Algorithms {#sec:ddqn}
**Double DQN** is our port of the tutorial agent. Online and target networks are the Nature CNN
(conv 8×8/4, 32 → 4×4/2, 64 → 3×3/1, 64 → 512 → 2; 1,685,154 parameters), trained with the
target of @sec:bg-ddqn, a SmoothL1 loss and Adam [@kingma2015]. Unlike the tutorial, truncations
bootstrap, the replay buffer stores uint8 frames, and all randomness is seeded. Its exploration
schedule would leave a 1M-step run mostly random (@sec:bg-mario), so we decay $\varepsilon$ linearly
over the first 10% of the budget, as in SB3's DQN (decision 1).
<!-- src: reports/stage-1-baseline/pytorch-tutorial-reference.md (parameters); ddqn_default_1-1_s0/summary.json (config.agent) -->

**PPO** uses Stable-Baselines3 2.9.2 [@raffin2021] with the RL Zoo Atari settings [@raffin2020],
the same CNN body with policy and value heads on the 512-unit layer (1,685,667 parameters), and
8 parallel environments (@tbl:hp).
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

PPO's reward is scaled by 1/15 (decision 9): unscaled, every PPO seed collapsed early
(@sec:res-stage2). The scale plays the role for PPO's value loss that the Huber loss plays for DDQN;
max-x does not depend on it.
<!-- src: stages/stage-2-dqn-vs-ppo/README.md decision 9; reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 3;
alt9_ppo_rs15_s*/summary.json config.run.reward_scale = 0.0667 -->

## Fairness rules {#sec:fairness}
Both algorithms share the budget (1M agent steps, summed over PPO's environments), seeds 0–2, the
level, reward, actions, `make_env`, the CNN body, Adam and the evaluator; compared arms run on one GPU.
Each keeps its own standard hyperparameters ("as commonly configured"), and nothing changes between
seeds or after results are seen. The baselines **Random** and **Always-Right** use the same evaluator.

## Evaluation protocol and metrics {#sec:eval}
Because a deterministic policy replays one episode (@sec:dynamics), the evaluator perturbs every
episode: a **random start** of 0–30 steps from {NOOP, right, right+A}, then **$\varepsilon$ =
0.05** [@mnih2015]. Both depend only on (evaluation seed, episode), so episode *i* is perturbed
identically for every checkpoint and algorithm. Every 50k steps the agent plays 10 episodes (cap
2,000 steps, seed 1000): DDQN greedily, PPO with its top action, and sampled as a second line. The
**score** of a run, fixed in advance, is the mean max-x over the **last 3** evaluation points (30
episodes); the best point would tune on the evaluation. Stage 4 plays the final checkpoints for 30
episodes on 1-1 and on 1-2 with the same perturbations.
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (decisions 5 and 8, decided 2026-11-22) -->

**Metrics.** Success is the completion rate and max-x; return is secondary. Seed values are
reported with mean ± sample std and a seed-bootstrap 95% CI of the mean (B = 10,000) [@agarwal2021];
with n = 3 the interval cannot exceed the seed range, so the seed-by-seed ordering is the more robust
statement. Transfer is the ratio max-x(1-2) / max-x(1-1) read with the difference to random play on
1-2. Reward-hacking flags (stalling, clock-outs, jump spam, score farming, return rising while max-x
is flat) are heuristics that point to curves and videos.

## Compute {#sec:compute}
The emulator runs on the CPU at about 1,300 steps/s per environment, so training is
environment-bound. Stage 2 and the PPO arm of stage 3 ran on an **AMD RX 7900 XTX** (PPO 479–863,
DDQN 123–130 agent steps/s); the stage-2 replication and the DDQN arm of stage 3 on an **NVIDIA GTX
1080** (PPO 535–788, DDQN 72.5–80.2 steps/s).
<!-- src: experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/scores.csv train_steps_per_s
(DDQN 122.8 / 130.0 / 130.0; PPO 1/15 726.3 / 731.0 / 479.3); experiments/stage-3-reward-shaping/2026-11-24_node-ppo
analysis/scores.csv (shaped PPO 841.8 / 841.4 / 863.1); compute.md (1,332 / 1,297 env steps/s);
main-gtx1080 summary.json totals (PPO 535.1 / 647.9 / 788.2; DDQN 80.2 / 77.2 / 77.1); stage-3 GTX record
(72.7 / 72.5 / 72.9 steps/s, wall 13,710-13,796 s). Detail: compute.md and the experiment records above. -->

## Hyperparameter sensitivity and tuning {#sec:tuning}
Tuning is kept apart from the main comparison, in two parts.

1. **Sensitivity study (done).** Before the main runs, the open stage-2 decisions were tested by
   changing **one setting at a time**, 3 seeds × 1M steps each on the RX 7900 XTX (@tbl:alts); the
   team then fixed @tbl:hp, and only PPO's reward scale changed from the proposal.
2. **Learning-rate × batch tuning (in progress).** A one-seed screen (seed 10) at the full budget,
   1-1 and the default reward only: DDQN learning rate {1, 2.5, 5}×10⁻⁴ × batch {32, 64} on the GTX
   1080, and, as a labelled extra, PPO learning rate {1, 2.5, 5}×10⁻⁴ × minibatch {128, 256} on the
   RX 7900 XTX; the best configuration and the default are then confirmed on seeds 11–12. Tuning
   never uses the main seeds 0–2 or level 1-2.

<!-- src: reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 2; stages/stage-3-reward-shaping/README.md
"Limited tuning plan" and decision 5; baruh/comms/to-alon/2026-11-24T2000_re-options-decisions.md (option A:
PPO screen, 6 jobs, seed 10, default reward 1/15, main 2ffdcb3; follow-up best + anchor 2.5e-4/256 on seeds 11-12;
DDQN grid running on the GTX 1080) -->

## Reproducibility {#sec:repro}
Every script writes only under `--out` (`metrics.csv`, `eval.csv`, and a `summary.json` with config,
commit, versions and device) and has a self-test. The stage-1 floor reproduces to the digit from a clean checkout; on the GTX 1080,
hard-killed and resumed runs were bit-identical to uninterrupted ones (with `--deterministic`), and
the evaluator gives identical episodes on CUDA and CPU. On the RX 7900 XTX, same-seed DDQN reruns
drifted apart even with `--deterministic`, because MIOpen times its kernel choice anew in each
process; with `MIOPEN_FIND_MODE=FAST` (now in the code) same-seed 1M-step reruns are bit-identical.
The earlier runs are **reruns that share a seed and their early training**: 13 such DDQN runs with the
agreed settings give 1013.8 ± 197.0 (693.9–1324.4), our measure of DDQN's run-to-run noise. Over them
the seed explains nothing measurable (intraclass correlation ≈ 0), which three seeds cannot rule out.
Final commit: [[TBD: commit hash of the final run set]].
<!-- src: stages/stage-5-report/README.md (floor-replay PASS); stages/stage-0-environment/RUNNING.md section 2
(resume_check.py PASS, PR #7); stage-3 record (CUDA vs CPU re-eval identical, 970.53 / 429.27);
Alon, comms 2026-11-23T0420 and T1140 (drift, cause, fix PR #11); 13 runs: reports/stage-3-reward-shaping/
main-gtx1080-2026-11-22.md section 2; wording and ICC: Alon, comms 2026-11-24T1110 section 5. -->
