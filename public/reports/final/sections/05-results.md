# Results {#sec:results}

<!-- Rewritten 2026-11-22 (Baruh's agent); stage 3 completed on both algorithms and the tuning
subsection added 2026-11-24; tightened under PAGE-PLAN.md (no appendix: the per-seed stage-3 table, the stage-3
figure fig_stage3_gtx.png and secondary stage-2 detail now live only in the linked stage reports).
Sources (every number below has a src comment):
  S1  experiments/stage-1-baseline/2026-11-19_baselines-1-1/ ; reports/stage-1-baseline/baselines-and-pilot.md
  S2  reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md ;
      experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/ (scores.csv, groups.csv, seed_stats.json)
  S2g reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md (GTX 1080 replication)
  S3  reports/stage-3-reward-shaping/pilot-2026-11-20.md (pilot)
  S3m reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md ;
      experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/analysis/ (DDQN arm)
  S3p reports/stage-3-reward-shaping/ppo-node-2026-11-24.md ;
      experiments/stage-3-reward-shaping/2026-11-24_node-ppo/analysis/stats.json (PPO arm)
  S4  reports/stage-4-generalization/main-node-2026-11-22.md ;
      experiments/stage-4-generalization/2026-11-22_node-stage4/analysis/node_stage4_stats.json -->

All results are max-x (furthest x-position per episode) on 1-1 unless stated, given as
mean ± sample std over n = 3 seeds with seed-bootstrap 95% CIs in brackets (@sec:eval).
<!-- src: S2, S3m, S3p, S4 (bootstrap B = 10,000, rng seed 0) -->

## The non-learning floor {#sec:res-floor}
No non-learning policy completes 1-1. Random play reaches a mean max-x of 661.7 over 90 plain
episodes, and Always-Right dies at the first Goomba (x = 296); the evaluation perturbations
(@sec:eval) raise them to **844.6** and **309.4**, the references we compare against.
<!-- src: S1 (661.7 pooled 3x30, 296); S2g section 4 / S4 summary.json references (844.57, 309.4) -->

## Double DQN vs PPO on 1-1 (stage 2) {#sec:res-stage2}
Both arms ran on the same GPU (RX 7900 XTX) with the agreed settings (@tbl:hp).

Table: Stage 2, 1-1, 1M agent steps: score per seed (mean max-x, last 3 evaluation points, 30
episodes). PPO is scored with its top action; "PPO sampled" re-evaluates the same checkpoints with
sampled actions. {#tbl:stage2}

| Seed | DDQN | PPO (1/15) | PPO sampled | DDQN − PPO |
|---|---|---|---|---|
| 0 | 1191.8 | 636.3 | 709.5 | +555.5 |
| 1 | 1077.2 | 1028.7 | 881.1 | +48.4 |
| 2 | 1258.7 | 714.6 | 684.6 | +544.1 |
| Mean ± std | **1175.9 ± 91.8** | **793.2 ± 207.7** | 758.4 ± 107.0 | **+382.7** |
| 95% CI | [1077.2, 1258.7] | [636.3, 1028.7] | [684.6, 881.1] | **[+153.1, +570.2]** |
| vs random 844.6 | +331.3 | −51.4 | −86.2 | |

<!-- src: S2 sections 1 and 2; seed_stats.json groups ddqn_main, ppo_main_rs15, ppo_main_rs15_eval_sampled,
differences "ddqn_main - ppo_main_rs15 (PRIMARY)"; vs random = mean - 844.6 -->

- **Every DDQN seed is ahead of every PPO seed**, also against sampled PPO (+417.5 [+291.5,
  +543.5]). DDQN is 331 above random play; PPO is at the random level. No final-window episode
  (0 of 90 per arm) reaches the flag; training episodes do 7 / 4 / 3 (DDQN) and 3 / 5 / 4 times (PPO).
  <!-- src: S2 summary; seed_stats.json "ddqn_main - ppo_main_rs15_eval_sampled"; scores.csv train_flag_gets -->
- **Learning curves** (@fig:eval). DDQN's seed-mean curve is above PPO's at 19 of 20 points.
  <!-- src: S2 section 1; curves.csv -->

![Stage 2 on the RX 7900 XTX. (a) Evaluation mean max-x every 50k agent steps (10 episodes per
point; greedy DDQN, top-action PPO); line = seed mean, band = min–max over 3 seeds for the main arms;
shaded = final window; dashed = random play under the same protocol. (b) Training-episode max-x
(100-episode moving mean) under the behaviour policies. Also shown: PPO at reward scale 1 (ablation)
and DDQN with 7 actions (extra result).](../figures/fig_stage2_node.png){#fig:eval width=80%}

**PPO stability (decision 9).** Unscaled, every PPO seed collapsed early (approximate KL up to
0.87–1.08 against a clip range of 0.1, entropy 0.000–0.006 nats; uniform: 0.69). At 1/15 no seed
collapsed (KL ≤ 0.037, entropy ≥ 0.35), and the score rose from 637.5 to 793.2 (+155.7 [−67.9, +391.2]).
<!-- src: S2 section 3; seed_stats.json ppo_stability and differences -->

**Replication and cost.** On a GTX 1080 (PPO at scale 1.0) PPO agrees (641.7 vs 637.5) and DDQN
scores 1018.2 ± 115.2, inside the 13-run DDQN spread (@sec:repro). A PPO run costs about 4× less
wall-clock time than a DDQN run (1,831.0 vs 8,083.6 s on the RX 7900 XTX).
<!-- src: S2 section 4; S2g section 1; S3m section 2; node-decisions scores.csv wall_time_s means -->

## Hyperparameter sensitivity and tuning {#sec:res-tuning}
@tbl:alts gives the sensitivity study of @sec:tuning: each alternative changes one setting, with
3 seeds × 1M steps, against the agreed choice.

Table: Sensitivity study: the nine stage-2 decision tests (score, mean ± std over seeds 0–2; one
change at a time; decisions 5 and 8 re-evaluate saved checkpoints; decisions 4 and 7 are operational).
Agreed choice first. {#tbl:alts}

| # | Setting | Agreed | Alternatives (Δ vs agreed) |
|---|---|---|---|
| 1 | DDQN ε | linear to 0.05 by 100k: 1175.9 ± 91.8 | 0.1 at 200k: 982.4 (−193.5); 0.1 at 100k: 771.6 (−404.3); tutorial: 657.7 (−518.2) |
| 2 | DDQN γ | 0.9 | 0.99: 753.4 ± 226.9 (−422.5) |
| 3 | Actions (DDQN) | 2 | 7 (`SIMPLE_MOVEMENT`): **1532.9 ± 115.0 (+357.0)** |
| 5 | Evaluation (DDQN / PPO 1.0) | mixed starts: 1175.9 / 637.5 | 2-action starts: 1246.5 / 619.9; sticky (p 0.25): 1043.6 / 610.5 |
| 6 | PPO (scale 1.0) | 8 envs, tutorial CNN: 637.5 ± 145.2 | 16 envs: 656.2 (+18.7); NatureCNN: 680.9 (+43.4) |
| 8 | PPO eval (1/15) | top action: 793.2 ± 207.7 | sampled: 758.4 ± 107.0 (−34.8) |
| 9 | PPO reward scale | 1/15 | 1.0: 637.5 ± 145.2 (−155.7) |

<!-- src: S2 section 2 table (vs agreed = alternative - agreed); groups.csv -->

Every agreed-ε seed beats every seed of each other schedule, and $\gamma$ = 0.99 is worse for all
three DDQN seeds (−422.5 [−655.1, −212.2]). The **action set is the largest effect**: 7 actions add
+357.0 [+222.8, +491.2] and give the only evaluation completions (2 of 90), an extra result outside
the main comparison. PPO's architecture choices move it by less than 50.
<!-- src: S2 section 2 readings 1-3; seed_stats.json "ddqn_7actions - ddqn_main (decision 3)", "ddqn_main - ddqn_gamma099" (sign flipped) -->

**Learning rate × batch** (one-seed screen, seed 10, 1-1, default reward; @sec:tuning). DDQN on the
GTX 1080, lr {1, 2.5, 5}×10⁻⁴ × batch {32, 64}: [[TBD: result of the DDQN screen (running)]]. PPO on
the RX 7900 XTX, lr {1, 2.5, 5}×10⁻⁴ × minibatch {128, 256}: [[TBD: result of the PPO screen (queued)]].
Confirmation of the best configuration and the default on seeds 11–12: [[TBD: result (planned)]].
<!-- src: baruh/comms/to-alon/2026-11-24T2000_re-options-decisions.md (option A, node order) -->

## Reward shaping (stage 3) {#sec:res-shaping}
**Pilot.** In a 100k-step PPO pilot one shaped seed collapsed into "run right, never jump, die at
x = 296": under the uncapped stall term an early death (+154) pays more than progressing and then
stalling (≈ −200). The hacking heuristics missed this *giving up*.
<!-- src: S3 summary, collapse observations, scenario returns -->

**Main comparison.** Each algorithm was trained with the shaped reward (@tbl:reward-shaped), 3 seeds
× 1M steps, and compared with its default-reward stage-2 runs on the same GPU (@tbl:stage3); only the
reward differs.
<!-- src: S3m Setup; S3p Setup; configs identical key by key except the reward -->

Table: Stage 3, 1-1: score (mean max-x, last 3 evaluation points, 30 episodes), mean ± std over 3
seeds; difference = shaped − default with the CI paired by seed. Per-seed values: stage-3 reports. {#tbl:stage3}

| Algorithm (GPU) | Default | Shaped | Shaped − default | Seeds ahead | Train flags (def. / sh.) |
|---|---|---|---|---|---|
| DDQN (GTX 1080) | 1018.2 ± 115.2 | 832.8 ± 224.3 | −185.3 [−566.0, +86.3] | 1 of 3 | 4 / 4 |
| PPO 1/15 (RX 7900 XTX) | 793.2 ± 207.7 | 781.3 ± 196.7 | −11.9 [−359.5, +372.1] | 1 of 3 | 12 / 25 |

<!-- src: S3m section 1 (scores.csv; stats.json paired bootstrap); S3p section 1 and 2 (stats.json
shaped_minus_default, totals.flag_gets 3/5/4 vs 11/10/4) -->

- **No detectable difference with 3 seeds, on either algorithm.** The per-seed differences change
  sign and both paired CIs cover 0. With σ = 197.0 per run (13 runs, @sec:repro), two 3-run means
  differ with SD 160.8, so the DDQN gap is −1.15 SD; the PPO gap is −0.07 SD (pooled SD 202.3).
  Effects below about 240–330 are undetectable. No shaped run completes 1-1 in evaluation.
  <!-- src: S3m section 2; S3p section 1 (noise) -->
- **No collapse and no reward hacking.** No run-level hacking flag fired in the 12 runs, and shaped
  PPO kept an entropy ≥ 0.31 nats in every update. DDQN received the +500 bonus in 4 of 20,021
  episodes and −100 in almost all, and its stall term shrank to −1…−3 per episode, so the shaped
  reward acted mostly as a dense progress signal, like the default one.
  <!-- src: S3m section 3 (hacking.run_flags; metrics.csv components); S3p section 2 -->

## Zero-shot generalization 1-1 → 1-2 (stage 4) {#sec:res-gen}
The final checkpoints of the stage-2 and stage-3 runs were evaluated on 1-1 and the unseen 1-2, 30
episodes per checkpoint, mode and level, with the same perturbations and references (@tbl:gen, @fig:gen).
<!-- src: S4 protocol; summary.json args of all jobs; S3p section 3 -->

Table: Stage 4: mean max-x on 1-1 and 1-2 (final checkpoints, 30 episodes; mean ± std over 3 seeds;
references = one 30-episode run). "Shaped" = the stage-3 runs (DDQN on the GTX 1080, the rest on the RX 7900 XTX); the GTX 1080 default DDQN row is in the stage-4 report; "Right+jump" = the
fixed action. Ratio = 1-2 mean / 1-1 mean. The 7-action DDQN is compared with random play over 7
actions (553.9). "x < 200" = share of 1-2 episodes that end before the first Goomba pair. {#tbl:gen}

| Group | 1-1 | 1-2 | Ratio | 1-2 − rand. | x < 200 |
|---|---|---|---|---|---|
| DDQN | 1122.1 ± 19.2 | 447.5 ± 95.3 | 0.40 | −200.7 | 0.42 |
| DDQN shaped, GTX | 827.2 ± 232.0 | 495.5 ± 158.8 | 0.60 | −152.7 | 0.34 |
| PPO top | 753.8 ± 311.3 | 390.4 ± 0.4 | 0.52 | −257.8 | 0.53 |
| PPO sampled | 853.4 ± 75.5 | **573.5 ± 66.1** | 0.67 | −74.7 | 0.30 |
| PPO shaped, top | 705.0 ± 176.3 | 388.3 ± 11.3 | 0.55 | −259.9 | 0.53 |
| PPO shaped, sampled | 840.8 ± 38.6 | 558.2 ± 54.9 | 0.66 | −90.0 | 0.34 |
| DDQN 7 act. | **1559.5 ± 87.6** | 364.9 ± 149.0 | 0.23 | −189.0 | 0.50 |
| Random | 844.6 | 648.2 | 0.77 | 0 | 0.23 |
| Right+jump | 474.5 | 390.6 | 0.82 | −257.6 | 0.53 |

<!-- src: S4 table; node_stage4_stats.json groups / references (share_x_lt_200_1-2); shaped PPO rows:
S3p section 3, 2026-11-24_node-ppo/analysis/stats.json stage4 -->

![Zero-shot transfer of the final checkpoints: mean max-x on the training level 1-1 and the unseen
1-2. Agent bars = mean over 3 seeds, error bars = sample std over seeds; reference bars = one
30-episode run. Dashed: random play on 1-2.](../figures/fig_stage4_all.png){#fig:gen width=80%}

- **No agent transfers.** No checkpoint reaches the flag on 1-2, and every group is below random
  play there. DDQN gives the same result on both GPUs (447.5 vs 448.0).
  <!-- src: S4 summary; node_stage4_stats.json ddqn_node_minus_gtx_1-2 -->
- **Top-action PPO turns into a fixed policy.** On 1-2, 86 of its 90 episodes (72 of 90 with the
  shaped reward) equal the fixed right + jump reference in max-x and length. Sampled PPO is the best
  agent on 1-2, 126.0 [26.7, 236.0] ahead of DDQN, which leads the top action (+57.0 [−52.7, +112.9]):
  the evaluation mode decides the order on 1-2.
  <!-- src: S4 section 2; node_stage4_stats.json episodes_equal_always_right_jump, differences; S3p section 3 -->
- **More 1-1 skill, less transfer.** The 7-action DDQN is the only agent that reaches the flag on
  1-1 (4 of 90 episodes), and it keeps only 23% of its progress on 1-2.
  <!-- src: S4 (flags 2 / 1 / 1 of 30 on 1-1) -->
- **No detectable effect of shaping on transfer, with 3 seeds.** Shaped − default on 1-2 = +47.5
  [−101.5, +157.6] for DDQN, and −2.1 (top action) and −15.3 (sampled) for PPO. The higher DDQN ratio
  comes from the weaker 1-1 score.
  <!-- src: S3m section 4; S4 differences (paired by seed); S3p section 3 -->
