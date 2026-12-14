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
      experiments/stage-4-generalization/2026-11-22_node-stage4/analysis/node_stage4_stats.json
  S3t reports/stage-3-reward-shaping/tuning-2026-11-27.md ;
      experiments/stage-3-reward-shaping/2026-11-26_tuning-gtx1080/analysis/stats.json (lr x batch tuning)
  S6  reports/stage-6-novelty/main-node-2026-11-27.md ;
      experiments/stage-6-novelty/2026-11-26_node/analysis/stats.json (novelty A/B; 1-1 scores from the job logs) -->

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

**Replication and cost.** A GTX 1080 replication agrees (PPO 641.7, DDQN 1018.2 ± 115.2). A PPO run takes about
a quarter of a DDQN run's time.
<!-- src: S2 section 4; S2g section 1; S3m section 2; node-decisions scores.csv wall_time_s means -->

## Hyperparameter sensitivity and tuning {#sec:res-tuning}
@tbl:alts gives the sensitivity study of @sec:tuning: each alternative changes one setting, with
3 seeds × 1M steps, against the agreed choice.

Table: Sensitivity study: the nine stage-2 decision tests (score, mean ± std over seeds 0–2; one
change at a time; decisions 5 and 8 re-evaluate saved checkpoints; decisions 4 and 7 are operational).
Agreed choice first. Rows T: the learning-rate × batch tuning on tuning seeds (DDQN 10–12, PPO 10 only). {#tbl:alts}

| # | Setting | Agreed | Alternatives (Δ vs agreed) |
|---|---|---|---|
| 1 | DDQN ε | linear to 0.05 by 100k: 1175.9 ± 91.8 | 0.1 at 200k: 982.4 (−193.5); 0.1 at 100k: 771.6 (−404.3); tutorial: 657.7 (−518.2) |
| 2 | DDQN γ | 0.9 | 0.99: 753.4 ± 226.9 (−422.5) |
| 3 | Actions (DDQN) | 2 | 7 (`SIMPLE_MOVEMENT`): **1532.9 ± 115.0 (+357.0)** |
| 5 | Evaluation (DDQN / PPO 1.0) | mixed starts: 1175.9 / 637.5 | 2-action starts: 1246.5 / 619.9; sticky (p 0.25): 1043.6 / 610.5 |
| 6 | PPO (scale 1.0) | 8 envs, tutorial CNN: 637.5 ± 145.2 | 16 envs: 656.2 (+18.7); NatureCNN: 680.9 (+43.4) |
| 8 | PPO eval (1/15) | top action: 793.2 ± 207.7 | sampled: 758.4 ± 107.0 (−34.8) |
| 9 | PPO reward scale | 1/15 | 1.0: 637.5 ± 145.2 (−155.7) |
| T | DDQN lr × batch (GTX 1080) | 2.5×10⁻⁴ / 32: 932.5 ± 132.3 | five others 812.1–1039.4; best 10⁻⁴ / 64: 1039.4 ± 78.4 (+106.9) |
| T | PPO lr × minibatch (1 seed; full grid in @sec:res-later) | 2.5×10⁻⁴ / 256: 664.0 | five others 570.4–1266.7; best 5×10⁻⁴ / 128: 1266.7 (+602.7) |

<!-- src: S2 section 2 table (vs agreed = alternative - agreed); groups.csv; rows T: S3t sections 1 and 2,
stats.json ddqn (minus_default), ddqn_summary.range_of_config_means, ppo_screen (minus_anchor) -->

Every agreed-ε seed beats every seed of each other schedule, and $\gamma$ = 0.99 is worse for all
three DDQN seeds (−422.5 [−655.1, −212.2]). The **action set is the largest effect**: 7 actions add
+357.0 [+222.8, +491.2] and give the only evaluation completions (2 of 90), an extra result outside
the main comparison. PPO's architecture choices move it by less than 50.
<!-- src: S2 section 2 readings 1-3; seed_stats.json "ddqn_7actions - ddqn_main (decision 3)", "ddqn_main - ddqn_gamma099" (sign flipped) -->

**Learning rate × batch** (rows T). **DDQN is flat:** the largest gain over the default (+106.9) is below
the SD of a difference of two 3-run means (130.4), so the default is kept. It is equally flat at
$\gamma$ = 0.99 (792.8–882.6). **PPO** was first screened with one seed; the full grid, with a second
discount, followed (@sec:res-later). No run of rows T completes 1-1 in its final window.
<!-- src: S3t section 1 (ddqn_summary sd_within_config_pooled 159.8, sd_of_difference_of_two_3run_means 130.4;
minus_default 1e-4/64 +106.9 and 5e-4/64 -120.4, ci95_unpaired; seed-10 caveat seed_marginal_mean 812.4 / 934.2 / 977.4,
seed10_minus_seeds11_12_by_config -4.3 to -482.1) and section 2 (SD of a single-run
difference ≈ 286 from the stage-3 PPO pooled SD 202.3; +602.7 / 286 ≈ 2.1; mb128 = 8 minibatches x 4 epochs;
shared seed 10; S3t Findings 2 and Limits, confirmation not run);
default on seeds 0-2: S3m section 1; completions: S3t summary (DDQN 0 of 540, PPO 0 of 180) -->

## Reward shaping (stage 3) {#sec:res-shaping}
**Pilot.** In a 100k-step pilot one shaped PPO seed learned to give up: run right, never jump and die early,
because stalling cost more than dying.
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

- **No detectable difference with 3 seeds, on either algorithm.** The per-seed differences change sign,
  both CIs cover 0, and effects below about 240–330 are undetectable.
  <!-- src: S3m section 2; S3p section 1 (noise) -->
- **No collapse and no reward hacking** was flagged in the 12 runs. The bonus and stall terms rarely fired, so the
  shaped reward acted mostly as a progress signal, like the default one.
  <!-- src: S3m section 3 (hacking.run_flags; metrics.csv components); S3p section 2 -->

## Zero-shot generalization 1-1 → 1-2 (stage 4) {#sec:res-gen}
The final checkpoints of the stage-2 and stage-3 runs were evaluated on 1-1 and the unseen 1-2, 30
episodes per checkpoint, mode and level, with the same perturbations and references (@tbl:gen).
<!-- src: S4 protocol; summary.json args of all jobs; S3p section 3 -->

Table: Stage 4: mean max-x on 1-1 and 1-2 (final checkpoints, 30 episodes; mean ± std over 3 seeds;
references = one 30-episode run). The shaped agents are in the stage-4 report. "Right+jump" = the
fixed action. Ratio = 1-2 mean / 1-1 mean. The 7-action DDQN is compared with random play over 7
actions (553.9). "x < 200" = share of 1-2 episodes that end before the first Goomba pair. {#tbl:gen}

| Group | 1-1 | 1-2 | Ratio | 1-2 − rand. | x < 200 |
|---|---|---|---|---|---|
| DDQN | 1122.1 ± 19.2 | 447.5 ± 95.3 | 0.40 | −200.7 | 0.42 |
| PPO top | 753.8 ± 311.3 | 390.4 ± 0.4 | 0.52 | −257.8 | 0.53 |
| PPO sampled | 853.4 ± 75.5 | **573.5 ± 66.1** | 0.67 | −74.7 | 0.30 |
| DDQN 7 act. | **1559.5 ± 87.6** | 364.9 ± 149.0 | 0.23 | −189.0 | 0.50 |
| Random | 844.6 | 648.2 | 0.77 | 0 | 0.23 |
| Right+jump | 474.5 | 390.6 | 0.82 | −257.6 | 0.53 |

<!-- src: S4 table; node_stage4_stats.json groups / references (share_x_lt_200_1-2); shaped PPO rows:
S3p section 3, 2026-11-24_node-ppo/analysis/stats.json stage4 -->

- **No agent transfers.** No checkpoint reaches the flag on 1-2, and every group is below random
  play there. DDQN gives the same result on both GPUs (447.5 vs 448.0).
  <!-- src: S4 summary; node_stage4_stats.json ddqn_node_minus_gtx_1-2 -->
- **Top-action PPO turns into a fixed policy:** 86 of its 90 episodes on 1-2 equal holding right + jump. Sampled PPO
  is the best agent there, 126.0 [26.7, 236.0] ahead of DDQN.
  <!-- src: S4 section 2; node_stage4_stats.json episodes_equal_always_right_jump, differences; S3p section 3 -->
- **More 1-1 skill, less transfer.** The 7-action DDQN is the only agent of @tbl:gen that reaches the
  flag on 1-1 (4 of 90 episodes), and it keeps only 23% of its progress on 1-2.
  <!-- src: S4 (flags 2 / 1 / 1 of 30 on 1-1) -->
- **No detectable effect of shaping on transfer** (DDQN +47.5 [−101.5, +157.6]; PPO −2.1).
  <!-- src: S3m section 4; S4 differences (paired by seed); S3p section 3 -->

## Novelty: training for transfer and PPO's collapse (stage 6) {#sec:res-novelty}
@tbl:novelty gives the studies of @sec:novelty-method; per-seed detail and a figure are in the stage-6 report.

Table: Novelty experiments (3 seeds × 1M steps, training changed only). "1-1 score" = training-time
score, mean ± std; Δ = minus the baseline (nearest row above without + or −), unpaired seed-bootstrap
CI. Stage 4: final checkpoints, 30 episodes per level, DDQN greedy, PPO top action; random play: 648.2 on 1-2. {#tbl:novelty}

| Group | 1-1 score | Δ 1-1 [95% CI] | Stage 4: 1-1 | 1-2 | 1-2 − rand. |
|---|---|---|---|---|---|
| DDQN (stage 2) | 1175.9 ± 91.8 | | 1122.1 | 447.5 | −200.7 |
| + augmentation | 768.2 ± 47.6 | −407.6 [−497.3, −312.6] | 868.3 | 364.3 | −283.9 |
| + random starts | 862.1 ± 228.5 | −313.8 [−555.7, −102.0] | 835.1 | 475.1 | −173.1 |
| + sticky 0.25 | 774.0 ± 51.8 | −401.9 [−492.5, −303.2] | 837.4 | 428.8 | −219.4 |
| + all three | 774.0 ± 58.1 | −401.9 [−500.1, −303.2] | 805.1 | **584.0** | **−64.2** |
| PPO 1.0 (stage 2) | 637.5 ± 145.2 | | 628.3 | 255.5 | −392.7 |
| + reward normalisation | **1863.2 ± 293.3** | **+1225.7 [+917.8, +1505.1]** | **1739.6** | 367.6 | −280.6 |
| − advantage normalisation | 689.2 ± 161.9 | +51.7 [−138.5, +241.9] | 815.0 | 273.1 | −375.1 |

<!-- src: S6 sections 1 and 2; stats.json groups (per_seed, mean, std), contrasts_1-1 (ci95_unpaired: A rows,
H5, H6, H7), stage4 ("| greedy" and "| top action + eps": 1-1 mean, 1-2 mean, 1-2_minus_random);
random 1-2 = stage4_random -->

**Novelty B: reward normalisation fixes PPO.** At scale 1.0 it turns PPO from the weakest setting into the best 1-1
agent up to that point, ahead of the main PPO (+1070.0) and DDQN (+687.3 [+395.1, +934.5]) with every seed.
It is also stable (KL at most 0.009, entropy at least 0.14 nats). Advantage normalisation has no detectable
effect, so the collapse is a reward-scale problem; whether adaptivity or just another scale fixes it was not tested.
<!-- src: S6 section 1; stats.json contrasts_1-1 B1, B1', ctx (ci95_unpaired), runs ppo_nr last3_eval_flags
8 / 12 / 3; ppo_nr per_seed 1964.1 / 2092.7 / 1532.8 vs ddqn_7act 1624.8 / 1569.9 / 1403.9;
KL / entropy: progress.csv of s6_ppo_nr_s0-2, comms 2026-11-26_stage6-and-ppo-tuning/run-records, recomputed 2026-12-08 -->

**It does not transfer:** on 1-2 it is below random with every seed, top action (367.6) and sampled (512.2).
<!-- src: S6 section 1 (1-1 -> 1-2); stats.json stage4 "ppo_nr | ..." (1-2_minus_random_ci95, ratio_of_means),
contrasts_stage4 "B1' ppo_nr top action - ddqn_base | 1-2" (ci95_unpaired) -->

**Novelty A: perturbations cost 1-1 skill.** Every variant lowers DDQN's 1-1 score by 314–408. Only all three together
may help on 1-2 (+136.6; paired CI [+40.4, +224.3], unpaired [−35.4, +307.9]): suggestive, not shown.
<!-- src: S6 section 2; stats.json contrasts_1-1 "A ..." (-313.8 to -407.6), runs vs ddqn_base min 1077.2;
contrasts_stage4 "A ... | 1-2" (-83.1 to +27.7), "A4 ddqn_all - ddqn_base | 1-2"; stage4 "ddqn_all | greedy" -->

**Decision.** The main comparison stays as fixed in advance: DDQN received no comparable fix.
<!-- src: S6 summary "Decision (Baruh, 2026-11-27)"; stages/stage-6-novelty/README.md status -->

## Later settings and longer training {#sec:res-later}
After the main comparison we tested stronger settings of both algorithms on the RX 7900 XTX.

Table: All main agents on 1-1, 3 seeds each. Score as in @tbl:stage2; flags = completed episodes in the
final window. 1-2: zero-shot, 30 episodes per network, DDQN greedy, PPO top action; random play 648.2.
Seeds 0–2, except the minibatch-128 PPO (seeds 10–12). {#tbl:all}

| Agent | Steps | 1-1 score | Flags | 1-2 |
|---|---|---|---|---|
| DDQN, main (@tbl:stage2) | 1M | 1175.9 ± 91.8 | 0 / 90 | 448 |
| DDQN, same settings, later rerun | 1M | 848.7 ± 79.2 | 0 / 90 | 472 |
| DDQN, 3-step returns + dueling | 1M | 1770.9 ± 159.6 | 11 / 90 | 417 |
| DDQN, main settings | 5M | 1707.6 ± 103.0 | 8 / 90 | – |
| PPO, main (@tbl:stage2) | 1M | 793.2 ± 207.7 | 0 / 90 | 390 |
| PPO, reward normalisation | 1M | 1863.2 ± 293.3 | 23 / 90 | 368 |
| PPO, $\gamma$ = 0.9 | 1M | 1608.2 ± 458.3 | 7 / 90 | 400 |
| PPO, $\gamma$ = 0.9, minibatch 128 | 1M | **1922.1 ± 179.8** | 22 / 90 | 412 |
| PPO, main settings | 5M | 1904.7 ± 246.1 | 27 / 90 | – |
| PPO, trained on six levels | 3M | 1774.0 ± 209.0 | 20 / 90 | 448 |

<!-- src: experiments/stage-6-novelty/2026-11-30_node-groups-1-3 and 2026-11-30_node-follow-ups;
stage-3-reward-shaping/2026-11-28_node-tuning; stage-2-dqn-vs-ppo/2026-11-27_node-5M (README tables);
412 = ppo_g09_lr2.5e-4_mb128 stage-4 evaluation -->

- **The discount matters most for PPO.** $\gamma$ = 0.9 beats 0.99 in all six learning-rate × minibatch
  settings, by 263 to 1101. The best cell is the best of 12, so its score is probably optimistic.
- **Three-step returns [@sutton2018, ch. 7] matter most for DDQN** (1677.5 ± 365.9 alone); the dueling
  network [@wang2016] alone stays within the noise (940.2 ± 78.2).
- **Training length matters.** In the 5M-step runs the two are level at 1M (848.7 DDQN, 809.8 PPO), and PPO's
  mean leads from 2M on; at 5M the gap (+197) is within PPO's seed spread.
- **Nothing transfers.** Even the agent trained on six levels, one of them underground, is below random on 1-2.

## Our innovation: changing the state {#sec:res-innovation}
All agents above see four gray frames. From one exact game state, two actions lead to at most two next
states, yet the agent must find this structure in 28,224 pixels. We therefore changed what the agent
sees; training and evaluation stay as in @sec:eval.

**Looks or layout?** We replayed 1-1 with a black sky: same layout and physics, new look. Four of five
agent groups fell to about random play (844.6) or below: the main DDQN from 1122 to 546, the 3-step
DDQN from 1471 to 672, PPO with $\gamma$ = 0.9 from 1912 to 775 and six-level PPO from 1616 to 855.
Normalised PPO fell less (1740 to 1206). A new look alone can break these agents, though it does not
explain all of the 1-2 gap: normalised PPO still scores 368 there.
<!-- src: experiments/stage-7-innovation/2026-12-07_b0-recolor/README.md -->

**Predicting the next state.** An encoder learned to predict its own next code from the current code and
the action (self-predictive representations [@schwarzer2021], with variance and covariance
terms against collapse [@bardes2022]). We froze it, and normalised PPO learned from its 32
numbers instead of the picture. Controls: an autoencoder that redraws the picture, as in
world models [@ha2018], and a random encoder.

Table: Normalised PPO on 1-1 by what it sees (final networks, 30 episodes, mean ± std over 3 PPO seeds,
one encoder per kind; all four are new GTX 1080 runs). "Trained" = weights PPO trains. 1-2 = top / sampled; random play 648.2. {#tbl:enc}

| PPO sees | Top action | Sampled | Trained | 1-2 |
|---|---|---|---|---|
| Next-state code | 1862 ± 12 | **1803 ± 31** | 75k | 329 / 505 |
| Picture | **1872 ± 130** | 1534 ± 104 | 1.69M | 396 / 563 |
| Random code | 1576 ± 134 | 1336 ± 56 | 75k | 223 / 232 |
| Autoencoder code | 1474 ± 206 | 1302 ± 144 | 75k | 332 / 463 |

<!-- src: experiments/stage-7-innovation/2026-12-08_b2-encoders/README.md -->

The next-state code beats both other codes with every seed. It ties with the picture on the top action and
leads with sampled actions, with 22 times fewer trained weights (and 178k frozen ones), but the encoders
saw 50,000 extra steps of play. It does not transfer either.

**Planning on a small state space.** Without a network, we grouped game-memory states (position, speed,
jump, nearest enemy) into cells, counted which cell follows which during 1M steps of play, and solved the
table by value iteration. With coarse cells each action leads to about 4 next cells and the plan scores
485, below random. Medium cells (2.9–3.0) reach 2349 and fine cells (2.3–2.4) **2606 ± 40**, finishing the
level in 57 of 90 episodes. The closer a state comes to one next state per action, the better the plan. This is
not a fair race against the pixel agents: it reads game memory and memorises 1-1.
<!-- src: experiments/stage-7-innovation/2026-12-08_b4-exact-solver/README.md -->

**Combining PPO and DDQN.** Adding DDQN's normalised values to PPO's log-probabilities gave 1901 on 1-1
against 1740 for its PPO parent. The gain is below PPO's seed SD (225), our criterion for continuing, so we stopped.
<!-- src: experiments/stage-7-innovation/2026-12-07_b3-hybrid/README.md -->

**A language model edits the weights.** A Claude model got our main DDQN (seed 0), a scoring tool and the rules
of the game in an isolated folder, and changed weights by hand: no gradients and no search over values [[TBD:
reference, "Sparks of Weight-Space Programming"]]. It chose its edits on practice games; the table shows 30 other games.

Table: Weight editing on 1-1 (mean over three attempts; gain per attempt over the unedited network, same 30 games). All attempts
start from one network, so they are not independent training seeds. {#tbl:wsp}

| Network | 1-1 | Gain per attempt | 1-2 | 1-3 |
|---|---|---|---|---|
| Unedited DDQN | 1105 | – | 502 | 374 |
| Edited by Opus 5.5 | 1277 | +131 / +202 / +183 | 510 | 403 |
| Edited by Fable 5.2 | **1433** | +429 / +208 / +350 | 484 | 558 |

<!-- src: experiments/stage-8-levels/2026-12-11_j2-j8-c1-scores, 2026-12-12_j3-fable-scores; gains from Alon's records on comms -->

Every attempt gained on 1-1, and none helped on 1-2. As a control, each scored edit was matched by random edits with
the same number of changed weights and the same L2 norm, and the best one on the practice games was kept. At the size of the
final edit, random edits wrecked the play in five of the six attempts (354–600 on practice games, unedited 1149): they
change 39–60% of the decisions, the model's edits 2–7%. The kept controls are therefore mostly the smallest edits, which
change almost nothing. So the gain does not come from the size of the change or from picking the best of several tries, but we did
not test random edits that change equally few decisions.
After 200k more training steps the edited network was not clearly better (1492 ± 155) than a nearly
unedited one (1382 ± 102).
<!-- src: experiments/stage-8-levels/2026-12-13_random-edit-sizes, 2026-12-11_j3-c3-scores -->

**A language model writes the whole network.** Fable 5.2 then got a network that reads a 13 × 16 object map from game
memory, with every weight set to 0, and wrote the weights by hand in one 86-minute attempt. We fixed the
bar beforehand: a three-rule network, also hand-written, that jumps at a wall, an enemy or a pit.

Table: Networks that read the object map (30 games per level and network; "7 test levels" = mean of distance divided by random play's). {#tbl:zero}

| Network | 1-1 | 1-2 | 1-3 | 7 test levels |
|---|---|---|---|---|
| Written from zero (1 network) | **2908** | 808 | 566 | **2.10** |
| Three hand-written rules | 1891 | 865 | 632 | 1.69 |
| DDQN trained on 1-1 (3 seeds) | 2264 | 594 | 384 | 1.23 |
| Random play | 845 | 648 | 333 | 1.00 |

<!-- src: experiments/stage-7-innovation/2026-12-13_write-from-zero, stage-8-levels/2026-12-14_write-from-zero-scores, 2026-12-11_j2-j8-c1-scores -->

It finished 1-1 in 24 of 30 games and beat the three rules by 1017 (SE 170) game by game. Its 488 hidden units
are readable rules, such as "pit edge ahead: press jump". This is one attempt, so we cannot say how often it works.
The model may also know the game from its own training, and it was told the game's rules; our trained agents had neither
advantage. On 1-2 and 1-3 the three simple rules did slightly better.

[[TBD: object-grid training details, fresh-seed confirmation]]
