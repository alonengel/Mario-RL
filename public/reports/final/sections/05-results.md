# Results {#sec:results}

<!-- Rewritten 2026-11-22 (Baruh's agent); stage 2 updated the same day to the agreed settings and
the node main runs. Sources (every number below has a src comment):
  S1  experiments/stage-1-baseline/2026-11-19_baselines-1-1/ ; reports/stage-1-baseline/baselines-and-pilot.md
  S2  reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md ;
      experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/ (scores.csv, groups.csv,
      seed_stats.json, recomputed from the eval.csv of the runs in alon/compute/results/to-baruh/)
  S2g reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md ;
      experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/ (GTX 1080 replication)
  S3  reports/stage-3-reward-shaping/pilot-2026-11-20.md (pilot)
  S3m reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md ;
      experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/analysis/ (scores.csv, curves.csv, stats.json)
  S4  reports/stage-4-generalization/main-node-2026-11-22.md ;
      experiments/stage-4-generalization/2026-11-22_node-stage4/analysis/node_stage4_stats.json (recomputed from
      the eval_levels.csv of the node jobs and of the two GTX 1080 records)
  S4p reports/stage-4-generalization/main-prelim-2026-11-21.md (GTX 1080 checkpoints, PPO at scale 1.0)
  FM  reports/final/figures/figures_manifest.json (numbers drawn in the make_figures.py figures) -->

All results are max-x (furthest x-position per episode) on 1-1 unless stated, given as
mean ± sample std over n = 3 seeds with seed-bootstrap 95% CIs in brackets (@sec:eval). The
stage-2 settings are the agreed ones (@tbl:hp). Stage 3 is **preliminary** (@sec:res-shaping).
<!-- src: S2, S3m, S4 (bootstrap B = 10,000, rng seed 0) -->

## The non-learning floor {#sec:res-floor}
No non-learning policy completes 1-1. Random play reaches a mean max-x of 661.7 over 90 plain
episodes, and Always-Right dies at the first Goomba (x = 296) every time. The evaluation protocol
adds ε-actions and random starts (@sec:eval), which raises both references to **844.6** (random)
and **309.4** (Always-Right) over 30 episodes. Learned agents are always compared with the
reference measured under the *same* protocol.
<!-- src: S1 (661.7 pooled 3x30, 296); S2g section 4 / S4 summary.json references (844.57, 309.4) -->

## Double DQN vs PPO on 1-1 (stage 2) {#sec:res-stage2}
Both arms ran on the same GPU (RX 7900 XTX) with the agreed settings: DDQN with 2 actions, PPO
with reward scale 1/15. @tbl:stage2 gives the protocol's score, the mean max-x of the last three
evaluation points (30 episodes per seed).

Table: Stage 2, 1-1, 1M agent steps: score per seed (mean max-x, last 3 evaluation points, 30
episodes). PPO is scored with its top action; "PPO sampled" re-evaluates the same checkpoints with
sampled actions (second line, decision 8). {#tbl:stage2}

| Seed | DDQN | PPO (1/15) | PPO sampled | DDQN − PPO |
|---|---|---|---|---|
| 0 | 1191.8 | 636.3 | 709.5 | +555.5 |
| 1 | 1077.2 | 1028.7 | 881.1 | +48.4 |
| 2 | 1258.7 | 714.6 | 684.6 | +544.1 |
| Mean ± std | **1175.9 ± 91.8** | **793.2 ± 207.7** | 758.4 ± 107.0 | **+382.7** |
| 95% CI | [1077.2, 1258.7] | [636.3, 1028.7] | [684.6, 881.1] | **[+153.1, +570.2]** |
| vs random 844.6 | +331.3 | −51.4 | −86.2 | |
| Completions (of 90) | 0 | 0 | 0 | |

<!-- src: S2 sections 1 and 2; seed_stats.json groups ddqn_main, ppo_main_rs15, ppo_main_rs15_eval_sampled,
differences "ddqn_main - ppo_main_rs15 (PRIMARY)"; vs random = mean - 844.6 -->

- **Every DDQN seed is ahead of every PPO seed**, also against sampled PPO (+417.5 [+291.5,
  +543.5]). DDQN is 331 above random play; PPO is at the random level. No final-window episode
  reaches the flag; training episodes do 7 / 4 / 3 (DDQN) and 3 / 5 / 4 times (PPO).
  <!-- src: S2 summary; seed_stats.json "ddqn_main - ppo_main_rs15_eval_sampled"; scores.csv train_flag_gets -->
- **Learning curves** (@fig:eval). DDQN's seed-mean curve is above PPO's at 19 of 20 points; it
  first reaches 1,000 at 650k, 450k and 650k steps, PPO only once (seed 1, 950k).
  <!-- src: S2 section 1; curves.csv; scores.csv distinct_of_30 -->

![Stage 2 on the RX 7900 XTX. (a) Evaluation mean max-x every 50k agent steps (10 episodes per
point; greedy DDQN, top-action PPO); line = seed mean, band = min–max over 3 seeds for the main arms;
shaded = final window; dashed = random play under the same protocol. (b) Training-episode max-x
(100-episode moving mean) under the behaviour policies. Also shown: PPO at reward scale 1 (ablation)
and DDQN with 7 actions (extra result).](../figures/fig_stage2_node.png){#fig:eval width=95%}

**Decision alternatives.** Each open setting was first tested on the same GPU with 3 seeds × 1M
steps, one change at a time (@tbl:alts); only the PPO reward scale changed from the proposal.

Table: Stage-2 decision alternatives (score, mean ± std over seeds 0–2; one change at a time;
decisions 5 and 8 re-evaluate saved checkpoints). Agreed choice first. {#tbl:alts}

| # | Setting | Agreed | Alternatives |
|---|---|---|---|
| 1 | DDQN ε | linear to 0.05 by 100k: 1175.9 ± 91.8 | 0.1 at 200k: 982.4 ± 120.5; 0.1 at 100k: 771.6 ± 148.8; tutorial: 657.7 ± 141.1 |
| 2 | DDQN γ | 0.9: 1175.9 | 0.99: 753.4 ± 226.9 |
| 3 | Actions (DDQN) | 2: 1175.9 | 7 (`SIMPLE_MOVEMENT`): **1532.9 ± 115.0** |
| 5 | Evaluation (DDQN / PPO 1.0) | mixed starts: 1175.9 / 637.5 | 2-action starts: 1246.5 / 619.9; sticky (p 0.25): 1043.6 / 610.5 |
| 6 | PPO (scale 1.0) | 8 envs, tutorial CNN: 637.5 ± 145.2 | 16 envs: 656.2 ± 107.1; NatureCNN: 680.9 ± 96.9 |
| 8 | PPO eval (1/15) | top action: 793.2 ± 207.7 | sampled: 758.4 ± 107.0 |
| 9 | PPO reward scale | 1/15: 793.2 ± 207.7 | 1.0: 637.5 ± 145.2 |

<!-- src: S2 section 2; groups.csv. Decision 4 (budget 1M) and 7 (three DDQN runs at once on the
node) are operational and have no score. -->

The **action set is the largest effect**: 7 actions add +357.0 [+222.8, +491.2] for DDQN, every
seed beats every 2-action seed, and they give the only evaluation completions (2 of 90); we report
this as an extra result outside the main comparison. γ = 0.99 is worse for all three DDQN seeds
(−422.5 [−655.1, −212.2]).
<!-- src: S2 section 2; seed_stats.json "ddqn_7actions - ddqn_main (decision 3)", "ddqn_main - ddqn_gamma099 (decision 2)" (sign flipped) -->

**PPO stability (decision 9).** At the unscaled reward every PPO seed collapsed early: the largest
approximate KL was 0.87, 1.08 and 0.49 against a clip range of 0.1, and the entropy reached
0.000–0.006 nats (uniform: 0.69). At 1/15 no seed collapsed (KL ≤ 0.037, entropy ≥ 0.35), and the
score rose from 637.5 to 793.2 (+155.7 [−67.9, +391.2]). DDQN is ahead at either scale.
<!-- src: S2 section 3; seed_stats.json ppo_stability and differences -->

**Replication and cost.** On a GTX 1080 (PPO at scale 1.0) PPO agrees (641.7 vs 637.5), but DDQN
scores 1018.2 ± 115.2, 157.7 [23.6, 287.2] lower. This is within DDQN's run-to-run spread: 13
distinct DDQN runs with the agreed settings on the RX 7900 XTX give 1013.8 ± 197.0 (693.9–1324.4,
@sec:repro), and all three GTX 1080 seeds lie in that range. Every DDQN seed still beats every
scale-1.0 PPO seed on both GPUs. A PPO run costs about 4× less wall-clock time than a DDQN run
(1,831.0 vs 8,083.6 s on the RX 7900 XTX).
<!-- src: S2 section 4; S2g section 1; S3m section 2 (13 node runs recomputed from Alon's eval.csv files) -->
<!-- src: experiments/.../2026-11-22_node-decisions scores.csv wall_time_s (DDQN main 8,397.14 /
7,891.38 / 7,962.19; PPO 1/15 1,548.47 / 1,560.82 / 2,383.65) -->

## Reward shaping (stage 3) {#sec:res-shaping}
**Pilot.** A 100k-step PPO pilot could not rank the rewards, but one shaped seed collapsed for
good into "run right, never jump, die at x = 296": under the uncapped stall term an early death
(+154) pays more than progressing and then stalling (≈ −200). The hacking heuristics missed this,
because it was *giving up*, not *gaming* the reward.
<!-- src: S3 summary, collapse observations, scenario returns -->

**Main comparison.** Double DQN with the agreed settings, 3 seeds × 1M steps per reward, on one
GPU (GTX 1080); the default arm reuses the stage-2 GTX 1080 runs, and the shaped arm differs only in
the reward (@tbl:reward-shaped). The result is **preliminary**: the stall term and reward scale
still await team approval.
<!-- src: S3m Setup; config identical key by key except the reward -->

Table: Stage 3, 1-1, Double DQN on the GTX 1080: score per seed (mean max-x, last 3 evaluation
points, 30 episodes). {#tbl:stage3}

| Seed | Default | Shaped | Shaped − default |
|---|---|---|---|
| 0 | 1147.6 | 581.6 | −566.0 |
| 1 | 980.0 | 903.8 | −76.2 |
| 2 | 926.8 | 1013.1 | +86.3 |
| Mean ± std | **1018.2 ± 115.2** | **832.8 ± 224.3** | **−185.3** |
| 95% CI | [926.8, 1147.6] | [581.6, 1013.1] | paired [−566.0, +86.3] |

<!-- src: S3m section 1; scores.csv; stats.json (paired bootstrap B = 10,000, rng 0) -->

![Stage 3 on the GTX 1080: evaluation mean max-x every 50k agent steps (10 episodes per point),
seed mean and min–max band of 3 seeds per reward; shaded = final window; dashed = random play under
the same protocol.](../figures/fig_stage3_gtx.png){#fig:shaping width=68%}

- **No evidence that shaping helps.** Shaped is ahead on 1 of 3 seeds and at 5 of 21 curve points
  (@fig:shaping), and completes 0 of 90 final-window episodes (default 1); both have 4 training
  flags. Most of the gap is shaped s0, which fell from 1228.8 (550k) to 418.1 at 1M in
  evaluation while its last 100 training episodes were the best of all six runs.
  <!-- src: S3m section 1 (curves.csv, stats.json train_last100_max_x) -->
- **The gap is within run-to-run noise.** With σ = 197.0 per run (13 runs, @sec:repro), two 3-run
  means differ with SD 160.8, so −185.3 is −1.15 SD; effects below about 240–320 are undetectable.
  <!-- src: S3m section 2 -->
- **Second comparison, other GPU.** Against the RX 7900 XTX runs (1175.9) shaped is −343.1
  [−572.0, −138.7], but these lie at the top of the 13-run spread; against its mean the gap is −181.0.
  <!-- src: S3m section 2, second comparison -->
- **No reward hacking.** No run-level flag fired, score farming never did, and death after a stall
  occurred in 0.4% vs 0.3% of training episodes. The agent received −100 for death in almost every
  episode, the +500 bonus in 4 of 20,021 episodes, and a stall term that shrank from −18…−31 to
  −1…−3 per episode (first vs last 100 episodes). So the shaped reward acted mostly as a dense progress signal, like the
  default one, which may explain why the arms barely differ.
  <!-- src: S3m section 3 (hacking.run_flags; metrics.csv components) -->

## Zero-shot generalization 1-1 → 1-2 (stage 4) {#sec:res-gen}
The final checkpoints of the stage-2 (RX 7900 XTX) and stage-3 (GTX 1080) runs were evaluated on
1-1 and the unseen 1-2, 30 episodes per checkpoint, mode and level, with the same perturbations and
references (@tbl:gen, @fig:gen).
<!-- src: S4 protocol; summary.json args of all jobs -->

Table: Stage 4: mean max-x on 1-1 and 1-2 (final checkpoints, 30 episodes; mean ± std over 3 seeds;
references = one 30-episode run). XTX = RX 7900 XTX; DDQN and PPO (1/15) are the stage-2 main runs,
"Shaped" the stage-3 runs; "Right+jump" = the fixed action. Ratio = 1-2 mean / 1-1 mean. The 7-action
DDQN is compared with random play over 7 actions (553.9). "x < 200" = share of 1-2 episodes that end
before the first Goomba pair. {#tbl:gen}

| Group | 1-1 | 1-2 | Ratio | 1-2 − rand. | x < 200 |
|---|---|---|---|---|---|
| DDQN, XTX | 1122.1 ± 19.2 | 447.5 ± 95.3 | 0.40 | −200.7 | 0.42 |
| DDQN, GTX | 996.3 ± 22.3 | 448.0 ± 32.5 | 0.45 | −200.2 | 0.43 |
| Shaped, GTX | 827.2 ± 232.0 | 495.5 ± 158.8 | 0.60 | −152.7 | 0.34 |
| PPO top | 753.8 ± 311.3 | 390.4 ± 0.4 | 0.52 | −257.8 | 0.53 |
| PPO sampled | 853.4 ± 75.5 | **573.5 ± 66.1** | 0.67 | −74.7 | 0.30 |
| DDQN 7 act. | **1559.5 ± 87.6** | 364.9 ± 149.0 | 0.23 | −189.0 | 0.50 |
| Random | 844.6 | 648.2 | 0.77 | 0 | 0.23 |
| Right+jump | 474.5 | 390.6 | 0.82 | −257.6 | 0.53 |
| Always-Right | 309.4 | 214.3 | 0.69 | −433.9 | 0.73 |

<!-- src: S4 table; node_stage4_stats.json groups / references (share_x_lt_200_1-2); the 7-action
DDQN is compared with random play over its own 7 actions (553.9) -->

![Zero-shot transfer of the final checkpoints: mean max-x on the training level 1-1 and the unseen
1-2. Agent bars = mean over 3 seeds, error bars = sample std over seeds; reference bars = one
30-episode run. Dashed: random play on 1-2.](../figures/fig_stage4_all.png){#fig:gen width=95%}

- **No agent transfers.** No checkpoint reaches the flag on 1-2, and every group is below random
  play there. DDQN gives the same result on both GPUs (447.5 vs 448.0).
  <!-- src: S4 summary; node_stage4_stats.json ddqn_node_minus_gtx_1-2, random_2act_episode_identical_node_jobs_and_gtx -->
- **Top-action PPO turns into a fixed policy.** On 1-2, 86 of its 90 episodes (29 / 30 / 27 per seed)
  are identical, in max-x and length, to the fixed right + jump reference (Right+jump). Sampled PPO is the best
  agent on 1-2, ahead of DDQN by 126.0 [26.7, 236.0]; with the top action DDQN is ahead (+57.0
  [−52.7, +112.9]). The evaluation mode thus decides the order on 1-2.
  <!-- src: S4 section 2; node_stage4_stats.json episodes_equal_always_right_jump, differences; S4p -->
- **More 1-1 skill, less transfer.** The 7-action DDQN is the only agent that reaches the flag on
  1-1 (4 of 90 episodes), and it keeps only 23% of its progress on 1-2.
  <!-- src: S4 (flags 2 / 1 / 1 of 30 on 1-1) -->
- **Shaping does not help transfer.** Shaped − default on 1-2 = +47.5 [−101.5, +157.6]. The higher
  ratio comes from the weaker 1-1 score.
  <!-- src: S3m section 4; S4 differences (paired by seed) -->
