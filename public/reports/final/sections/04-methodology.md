# Methodology {#sec:method}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, updated to the as-run configs and
the agreed stage-2 decisions 2026-11-22. Tightened 2026-11-24 under PAGE-PLAN.md (no appendix: compute
details, the evaluation table and the reproducibility detail now live only in the linked stage reports
and experiment records). Sources: public/stages/stage-2-dqn-vs-ppo/README.md (protocol),
public/stages/stage-3-reward-shaping/README.md (tuning plan), public/docs/agent-instructions/compute.md,
experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/ (summary.json of stage2_ddqn_s0-2 and
alt9_ppo_rs15_s0-2 in alon/compute/results/to-baruh/). -->

## Environment pipeline {#sec:pipeline}
Every environment uses the `baseline_ddqn.env.make_env` wrappers (trainers add `ShapedReward` via
`make_shaped_env`): `SuperMarioBros-1-1-v0` → `JoypadSpace` (2 actions) → [`ShapedReward`] →
`SkipFrame(4)` → grayscale → 84×84 resize → `FrameStack(4)` → uint8 (4, 84, 84). With the default
reward the outputs are bit-identical to `make_env`'s.

## Algorithms {#sec:ddqn}
**Double DQN** is our port of the tutorial agent. Online and target networks are the Nature CNN
(conv 8×8/4, 32 → 4×4/2, 64 → 3×3/1, 64 → 512 → 2; 1,685,154 parameters), trained with the
target of @sec:bg-ddqn, a SmoothL1 loss and Adam [@kingma2015]. Unlike the tutorial, truncations
bootstrap, the replay buffer stores uint8 frames, and all randomness is seeded. Its exploration
schedule would leave a 1M-step run mostly random (@sec:bg-mario), so we decay $\varepsilon$ linearly
over the first 10% of the budget, as in SB3's DQN (decision 1).
<!-- src: reports/stage-1-baseline/pytorch-tutorial-reference.md (parameters); ddqn_default_1-1_s0/summary.json (config.agent) -->

**PPO** uses Stable-Baselines3 2.9.2 [@raffin2021] with the RL Zoo Atari settings [@raffin2020]
(constant clip, no reward clipping), the same CNN body, policy and value heads on the 512-unit layer (1,685,667 parameters) and
8 parallel environments (@tbl:hp).
<!-- src: ppo_default_1-1_s0/summary.json (config.ppo.n_params) -->

Table: Hyperparameters of the main runs (from `summary.json`). {#tbl:hp}

| DDQN | Value | PPO | Value |
|---|---|---|---|
| learning rate | 2.5×10⁻⁴ | learning rate | 2.5×10⁻⁴, linear decay to 0 |
| batch | 32 | rollout; minibatch; epochs | 8 × 128; 256; 4 |
| update period; target sync | every 3 steps; 10k steps | clip range | 0.1, constant |
| replay buffer; burn-in | 100k; 10k steps | entropy; value coef.; grad clip | 0.01; 0.5; 0.5 |
| $\varepsilon$ | 1.0 → 0.05 over 100k steps | GAE $\lambda$ | 0.95 |
| $\gamma$ | 0.9 | $\gamma$ | 0.99 |
| reward | default, unscaled | reward | default × 1/15 |

PPO's reward is scaled by 1/15 (decision 9): unscaled, every PPO seed collapsed early
(@sec:res-stage2). The scale keeps PPO's value targets and value loss small;
max-x does not depend on it.
<!-- src: stages/stage-2-dqn-vs-ppo/README.md decision 9; reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 3;
alt9_ppo_rs15_s*/summary.json config.run.reward_scale = 0.0667 -->

## Fairness rules {#sec:fairness}
Both algorithms share the budget (1M agent steps, summed over PPO's environments), seeds 0–2, the
level, reward function (PPO's ×1/15), actions, `make_env`, the CNN body, Adam and the evaluator; compared arms run on one GPU.
Each keeps its standard hyperparameters; none changes between seeds, but PPO's reward
scale was chosen on seeds 0–2 (@sec:tuning). The baselines **Random** and **Always-Right** use the same evaluator.

## Evaluation protocol and metrics {#sec:eval}
Because a deterministic policy replays one episode (@sec:dynamics), the evaluator perturbs every
episode: a **random start** of 0–30 steps from {NOOP, right, right+A}, then **$\varepsilon$ =
0.05** [@mnih2015]. Both depend only on (evaluation seed, episode), so episode *i* is perturbed
identically for every checkpoint and algorithm. Every 50k steps the agent plays 10 episodes (cap
2,000 steps, seed 1000): DDQN greedily, PPO with its top action (sampled only in a stage-2 re-evaluation). The
**score** of a run, fixed in advance, is the mean max-x over the **last 3** evaluation points (30
episodes); the best point would tune on the evaluation. Stage 4 plays the final checkpoints for 30
equally perturbed episodes on 1-1 and 1-2.
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (decisions 5 and 8, decided 2026-11-22) -->

**Metrics.** Success is the completion rate and max-x; return is secondary. Seed values are
reported with mean ± sample std and a seed-bootstrap 95% CI of the mean (B = 10,000) [@agarwal2021];
with n = 3 the interval cannot exceed the seed range, so the seed-by-seed ordering is the more robust
statement. Transfer is the ratio max-x(1-2) / max-x(1-1) read with the difference to random play on
1-2. Reward-hacking flags (stalling, clock-outs, jump spam, score farming, return rising while max-x
is flat) are heuristics that point to curves and videos.

## Compute {#sec:compute}
The CPU emulator bounds PPO; in DDQN it is about 25–40% of a step. Stage 2 and the PPO arm of stage 3 ran on the **AMD RX 7900 XTX**,
the stage-2 replication and the DDQN arm of stage 3 on the **NVIDIA GTX 1080**.
<!-- src: experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/scores.csv train_steps_per_s
(DDQN 122.8 / 130.0 / 130.0; PPO 1/15 726.3 / 731.0 / 479.3); experiments/stage-3-reward-shaping/2026-11-24_node-ppo
analysis/scores.csv (shaped PPO 841.8 / 841.4 / 863.1); compute.md (1,332 / 1,297 env steps/s);
main-gtx1080 summary.json totals (PPO 535.1 / 647.9 / 788.2; DDQN 80.2 / 77.2 / 77.1); stage-3 GTX record
(72.7 / 72.5 / 72.9 steps/s, wall 13,710-13,796 s). Detail: compute.md and the experiment records above. -->

## Hyperparameter sensitivity and tuning {#sec:tuning}
Tuning had two parts; only the second is separate from the main comparison.

1. **Sensitivity study (done).** Alongside the main runs, the open stage-2 decisions
   were tested **one setting at a time**, seeds 0–2 × 1M steps each on the RX 7900 XTX (@tbl:alts). The main
   runs are its agreed cells; only PPO's reward scale changed from the proposal.
2. **Learning-rate × batch tuning (done).** On 1-1 at the full budget: learning rate {1, 2.5, 5}×10⁻⁴ ×
   batch {32, 64} for DDQN or minibatch {128, 256} for PPO (reward × 1/15), at $\gamma$ = 0.9 and 0.99,
   with tuning seeds 10–12. It never uses seeds 0–2 or level 1-2; a
   setting counts as better only beyond run-to-run noise.

<!-- src: reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 2; stages/stage-3-reward-shaping/README.md
"Limited tuning plan"; reports/stage-3-reward-shaping/tuning-2026-11-27.md Setup;
experiments/stage-3-reward-shaping/2026-11-26_tuning-gtx1080/README.md (18 DDQN runs, seed-10 commit 200f1a6,
seeds 11-12 d52a6a8; PPO screen 2ffdcb3, 6 runs) -->

## Novelty experiments {#sec:novelty-method}
Two small studies (stage 6) change **training only**, with 21 new runs and the stage-2 runs as baselines.
**Novelty A, training DDQN for transfer:** random-shift augmentation of replay batches, random starts,
sticky actions with $p$ = 0.25 [@machado2018], and all three. **Novelty B, why PPO collapses at reward
scale 1.0:** adaptive reward normalisation (SB3 `VecNormalize`: each reward is divided by a running
standard deviation of the discounted return), and no per-batch advantage normalisation at scale 1.0 and 1/15.
<!-- src: stages/stage-6-novelty/README.md sections 2-4 (hypotheses H1-H7, flags, run matrix);
experiments/stage-6-novelty/2026-11-26_node/README.md (21 runs + 8 stage-4 jobs, commit bf259b1,
baselines stage2_ddqn, stage2_ppo, alt9_ppo_rs15 at 0a9ef5d) -->

## Reproducibility {#sec:repro}
Every run records its config, commit, versions and device. On the GTX 1080, killed and resumed runs were
bit-identical to uninterrupted ones (with `--deterministic`, unused by main runs). On the RX 7900 XTX, same-seed DDQN reruns drifted because MIOpen re-times its
kernel choice in each process; `MIOPEN_FIND_MODE=FAST` (now in the code) makes them bit-identical. The 13 earlier
DDQN runs with the main settings give 1013.8 ± 197.0 (693.9–1324.4), our measure of run-to-run noise. The node ran
Python 3.14.3, the GTX 1080 machine 3.13. Final commit: [[TBD: commit hash of the final run set]].
<!-- src: stages/stage-5-report/README.md (floor-replay PASS); stages/stage-0-environment/RUNNING.md section 2
(resume_check.py PASS, PR #7); stage-3 record (CUDA vs CPU re-eval identical, 970.53 / 429.27);
Alon, comms 2026-11-23T0420 and T1140 (drift, cause, fix PR #11); 13 runs: reports/stage-3-reward-shaping/
main-gtx1080-2026-11-22.md section 2; wording and ICC: Alon, comms 2026-11-24T1110 section 5. -->
