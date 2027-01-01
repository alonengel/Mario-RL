# Methodology {#sec:method}

<!-- Draft, stage 5. Author: Baruh (agent); first draft 2026-11-20, updated to the as-run configs and
the agreed stage-2 decisions 2026-11-22. Tightened 2026-11-24 under PAGE-PLAN.md (no appendix: compute
details, the evaluation table and the reproducibility detail now live only in the linked stage reports
and experiment records). Sources: public/stages/stage-2-dqn-vs-ppo/README.md (protocol),
public/stages/stage-3-reward-shaping/README.md (tuning plan), public/docs/agent-instructions/compute.md,
experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/ (summary.json of stage2_ddqn_s0-2 and
alt9_ppo_rs15_s0-2 in alon/compute/results/to-baruh/). -->

## Environment pipeline {#sec:pipeline}
`make_env` builds `SuperMarioBros-1-1-v0` → `JoypadSpace` (2, 7 or 12 button combinations) → [`ShapedReward`] →
`SkipFrame(4)` → grayscale → 84×84 → `FrameStack(4)` → uint8 (4, 84, 84).
<!-- src: public/project/src/baseline_ddqn/env.py; --actions complex12 in experiments/stage-8-levels/2026-12-17_all-twelve-buttons/runs.csv -->

## Algorithms {#sec:ddqn}
**Double DQN** is our port of the tutorial agent. Online and target networks are the Nature CNN
(conv 8×8/4, 32 → 4×4/2, 64 → 3×3/1, 64 → 512 → one output per action; 1,685,154 parameters with 2 buttons), trained with the
target of @sec:bg-ddqn, a SmoothL1 loss and Adam [@kingma2015]. Unlike the tutorial, truncations
bootstrap, the replay buffer stores uint8 frames, all randomness is seeded, and $\varepsilon$ decays
linearly over the first 10% of the budget, as in SB3's DQN (decision 1; @sec:tuning).
<!-- src: reports/stage-1-baseline/pytorch-tutorial-reference.md (parameters); ddqn_default_1-1_s0/summary.json (config.agent) -->

**PPO** uses Stable-Baselines3 2.9.2 [@raffin2021] with the RL Zoo Atari settings [@raffin2020]
(constant clip, no reward clipping), the same CNN body, policy and value heads on the 512-unit layer (1,685,667 parameters with 2 buttons) and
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
(@sec:res-stage2).
<!-- src: stages/stage-2-dqn-vs-ppo/README.md decision 9; reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 3;
alt9_ppo_rs15_s*/summary.json config.run.reward_scale = 0.0667 -->

## Fairness rules {#sec:fairness}
Both algorithms share the budget (1M agent steps, summed over PPO's environments), seeds, level, reward,
actions, `make_env`, the CNN body, Adam and the evaluator. Each keeps its standard hyperparameters; PPO's reward
scale was chosen on seeds 0–2 (@sec:tuning). **Random** and **Always-Right** use the same evaluator.

## Evaluation protocol and metrics {#sec:eval}
Because a deterministic policy replays one episode (@sec:dynamics), the evaluator perturbs every
episode: a **random start** of 0–30 steps, each drawn from no button and the agent's own combinations, then **$\varepsilon$ =
0.05** [@mnih2015]. Both depend only on (evaluation seed, episode), so episode *i* is perturbed
identically for every checkpoint and algorithm. Every 50k steps the agent plays 10 episodes (cap
2,000 steps, seed 1000): DDQN greedily, PPO with its top action (sampled only in a stage-2 re-evaluation). The
**score** of a run, fixed in advance, is the mean max-x over the **last 3** evaluation points (30
episodes); the best point would tune on the evaluation. Stage 4 plays the final checkpoints for 30
equally perturbed episodes on 1-1 and 1-2.
<!-- src: stages/stage-2-dqn-vs-ppo/README.md (decisions 5 and 8, decided 2026-11-22) -->

**Headline scoring (12 buttons).** Each network is its final one, not a checkpoint picked by score. It plays 30
games of 1-1 with seed 1000, $\varepsilon$ = 0.05, the random start above and a cap of 2,000 decisions
(DDQN greedy, PPO top action); the score is the mean max-x, the flag is at x = 3,161, and each row is the mean of 3
networks (training seeds) unless stated. Yardsticks under this scorer: random play 561, a team member at the keyboard
1159 (40 games, without the perturbations) and the PPO of @vietnh2020 (one network per level, 7 buttons) 1742.
<!-- src: experiments/stage-8-levels/2026-12-17_all-twelve-buttons/README.md (Protocol row; random 561),
2026-12-28_j16-tuning-rows/README.md (Protocol), 2026-12-19_human-baseline/README.md (40 games, limits),
2026-12-08_researchers/README.md (vietnh1009 1-1 network 1,742 with its own 7 buttons; flag 3,161) -->

**Metrics.** Success is the completion rate and max-x; return is secondary. Seed values are
reported as mean ± sample std, with a seed-bootstrap 95% CI where useful (B = 10,000) [@agarwal2021];
with n = 3 the seed-by-seed ordering is the more robust statement. Transfer is read against random play on the new level.

## Compute {#sec:compute}
Runs used an **AMD RX 7900 XTX** and an **NVIDIA GTX 1080** (per run in each record); the CPU emulator bounds PPO.
<!-- src: experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/scores.csv train_steps_per_s
(DDQN 122.8 / 130.0 / 130.0; PPO 1/15 726.3 / 731.0 / 479.3); experiments/stage-3-reward-shaping/2026-11-24_node-ppo
analysis/scores.csv (shaped PPO 841.8 / 841.4 / 863.1); compute.md (1,332 / 1,297 env steps/s);
main-gtx1080 summary.json totals (PPO 535.1 / 647.9 / 788.2; DDQN 80.2 / 77.2 / 77.1); stage-3 GTX record
(72.7 / 72.5 / 72.9 steps/s, wall 13,710-13,796 s). Detail: compute.md and the experiment records above. -->

## Hyperparameter sensitivity and tuning {#sec:tuning}
With 2 buttons, the open stage-2 decisions were first tested **one setting at a time** (seeds 0–2, 1M steps,
@tbl:alts), then learning rate {1, 2.5, 5}×10⁻⁴ × batch (DDQN {32, 64}, PPO minibatch {128, 256}) at
$\gamma$ = 0.9 and 0.99 on tuning seeds 10–12, never on seeds 0–2 or level 1-2.

<!-- src: reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md section 2; stages/stage-3-reward-shaping/README.md
"Limited tuning plan"; reports/stage-3-reward-shaping/tuning-2026-11-27.md Setup;
experiments/stage-3-reward-shaping/2026-11-26_tuning-gtx1080/README.md (18 DDQN runs, seed-10 commit 200f1a6,
seeds 11-12 d52a6a8; PPO screen 2ffdcb3, 6 runs) -->

**12-button tuning.** With all 12 button combinations we started again from the stage-2 settings (1M steps, three
seeds). For DDQN, the tutorial's $\varepsilon$ (×0.99999975 per step, floor 0.1) is still 0.78 after 1M steps, so
$\varepsilon$ decays linearly from 1 to 0.05 in 100k steps; we then tried $\gamma$ = 0.99 and, as the headline
setting, 3-step returns [@sutton2018] with a dueling head [@wang2016]. For PPO, the stage-2 setting ($\gamma$ =
0.99, reward ÷ 15, minibatch 256) was replaced either by adaptive reward normalisation (@sec:novelty-method) or by
$\gamma$ = 0.9 with minibatch 128 (seeds 10–12); both are headline settings.
<!-- src: experiments/stage-8-levels/2026-12-28_j16-tuning-rows/README.md (ddqn-tuteps-b12, ddqn-g099-b12, ppo-main-b12);
2026-12-17_all-twelve-buttons/runs.csv (ddqn-base-b12 --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05;
ddqn-n3duel-b12 --n-step 3 --dueling; ppo-nr-b12 --normalize-reward; ppo-g09-b128-b12 --gamma 0.9 --batch-size 128, seeds 10-12) -->

## Novelty experiments {#sec:novelty-method}
Two 2-button studies (stage 6, 21 runs) change **training only**.
**Novelty A, training DDQN for transfer:** random-shift augmentation of replay batches, random starts,
sticky actions with $p$ = 0.25 [@machado2018], and all three. **Novelty B, why PPO collapses at reward
scale 1.0:** adaptive reward normalisation (SB3 `VecNormalize`: each reward is divided by a running
standard deviation of the discounted return), and no per-batch advantage normalisation at scale 1.0 and 1/15.
<!-- src: stages/stage-6-novelty/README.md sections 2-4 (hypotheses H1-H7, flags, run matrix);
experiments/stage-6-novelty/2026-11-26_node/README.md (21 runs + 8 stage-4 jobs, commit bf259b1,
baselines stage2_ddqn, stage2_ppo, alt9_ppo_rs15 at 0a9ef5d) -->

**Methods of our innovations.** The *object map* (@sec:objmap) replaces the picture. *Picture plus five
numbers* adds to the 4 gray frames one plane carrying Mario's x, y, speed, whether he is in the air, and the
nearest enemy, read from game memory. In *weight-space programming* [@takehi2026] a language model reads the network's
weights and the game's rules and edits weights by hand, with no gradients; each edited network plays 30 practice
games on a different seed (3000), and the model keeps the best network, within 10 editing steps and 20 such scorings.
*Repair* starts from a trained network, *from zero* from all-zero map-network weights. A separate program plays the kept
network once under the headline scoring. Control: random edits of the same size, one per scored network.
<!-- src: experiments/stage-8-levels/2026-12-29_j17-pixram-row/README.md (pixram, 5 planner numbers); public/project/src/weight_editing/__init__.py
and common.py (DEV_SEED 3000, FINAL_SEED 1000, random controls: same changed weights and L2 size per array);
experiments/stage-7-innovation/2026-12-13_write-from-zero/README.md (10 steps, 20 scoring calls of 30 practice games) -->

## Reproducibility {#sec:repro}
Every run records its config, commit, versions and device. Killed and resumed runs were bit-identical to
uninterrupted ones (GTX 1080, `--deterministic`); on the RX 7900 XTX, `MIOPEN_FIND_MODE=FAST` makes same-seed reruns
bit-identical. The 13 earlier DDQN runs with the main settings give 1013.8 ± 197.0, our measure of run-to-run noise. The last runs (the J17 row) used commit `b8ab5f6`; each run's commit is listed in its record's `runs.csv` or README.
<!-- src: stages/stage-5-report/README.md (floor-replay PASS); stages/stage-0-environment/RUNNING.md section 2
(resume_check.py PASS, PR #7); stage-3 record (CUDA vs CPU re-eval identical, 970.53 / 429.27);
Alon, comms 2026-11-23T0420 and T1140 (drift, cause, fix PR #11); 13 runs: reports/stage-3-reward-shaping/
main-gtx1080-2026-11-22.md section 2; wording and ICC: Alon, comms 2026-11-24T1110 section 5. -->
