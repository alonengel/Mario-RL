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
(100-episode moving mean). Also shown: PPO at reward scale 1 and DDQN with 7 actions.](../figures/fig_stage2_node.png){#fig:eval width=64%}

**PPO stability (decision 9).** Unscaled, every PPO seed collapsed early (largest approximate KL
0.49–1.08 against a clip range of 0.1, entropy 0.000–0.006 nats; uniform: 0.69). At 1/15 no seed
collapsed (KL ≤ 0.037, entropy ≥ 0.35), and the score rose from 637.5 to 793.2 (+155.7 [−67.9, +391.2]).
<!-- src: S2 section 3; seed_stats.json ppo_stability and differences -->

**Replication and cost.** A GTX 1080 replication keeps DDQN ahead (1018.2 ± 115.2, 158 lower; PPO 641.7 at scale 1.0). PPO runs take about
a quarter of DDQN's time.
<!-- src: S2 section 4; S2g section 1; S3m section 2; node-decisions scores.csv wall_time_s means -->

## Hyperparameter sensitivity and tuning {#sec:res-tuning}
@tbl:alts gives the sensitivity study of @sec:tuning: each alternative changes one setting, with
3 seeds × 1M steps, against the agreed choice.

Table: Sensitivity study: the stage-2 decisions with the largest effects (score, mean ± std over seeds 0–2; one
change at a time). Evaluation mode, PPO architecture and number of environments moved PPO by less than 50; see the stage-2 report. {#tbl:alts}

| # | Setting | Agreed | Alternatives (Δ vs agreed) |
|---|---|---|---|
| 1 | DDQN ε | linear to 0.05 by 100k: 1175.9 ± 91.8 | 0.1 at 200k: 982.4 (−193.5); 0.1 at 100k: 771.6 (−404.3); tutorial: 657.7 (−518.2) |
| 2 | DDQN γ | 0.9 | 0.99: 753.4 ± 226.9 (−422.5) |
| 3 | Actions (DDQN) | 2 | 7 (`SIMPLE_MOVEMENT`): **1532.9 ± 115.0 (+357.0)** |
| 9 | PPO reward scale | 1/15 | 1.0: 637.5 ± 145.2 (−155.7) |

<!-- src: S2 section 2 table (vs agreed = alternative - agreed); groups.csv -->

Every agreed-ε seed beats every seed of each other schedule, and $\gamma$ = 0.99 is worse for all
three DDQN seeds. The **action set gives the largest gain**: 7 actions add
+357.0 [+222.8, +491.2] and complete 2 of 90 evaluation episodes, an extra result outside
the main comparison.
<!-- src: S2 section 2 readings 1-3; seed_stats.json "ddqn_7actions - ddqn_main (decision 3)", "ddqn_main - ddqn_gamma099" (sign flipped) -->

**Learning rate × batch. DDQN is flat:** the largest gain over the default (+106.9) is below
the SD of a difference of two 3-run means (130.4), so the default is kept. It is equally flat at
$\gamma$ = 0.99 (792.8–882.6). PPO is not flat; @sec:res-later summarises its 12-cell grid.
<!-- src: S3t section 1 (ddqn_summary sd_within_config_pooled 159.8, sd_of_difference_of_two_3run_means 130.4;
minus_default 1e-4/64 +106.9 and 5e-4/64 -120.4, ci95_unpaired; seed-10 caveat seed_marginal_mean 812.4 / 934.2 / 977.4,
seed10_minus_seeds11_12_by_config -4.3 to -482.1) and section 2 (SD of a single-run
difference ≈ 286 from the stage-3 PPO pooled SD 202.3; +602.7 / 286 ≈ 2.1; mb128 = 8 minibatches x 4 epochs;
shared seed 10; S3t Findings 2 and Limits, confirmation not run);
default on seeds 0-2: S3m section 1; completions: S3t summary (DDQN 0 of 540, PPO 0 of 180) -->

## Reward shaping (stage 3) {#sec:res-shaping}
**Pilot.** In a 100k-step pilot one shaped PPO seed learned to give up: run right, never jump and die early,
likely because stalling cost more than dying.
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
- **No collapse and no reward hacking** was flagged in the 12 runs. The bonus and stall terms rarely fired.
  <!-- src: S3m section 3 (hacking.run_flags; metrics.csv components); S3p section 2 -->

## Zero-shot generalization 1-1 → 1-2 (stage 4) {#sec:res-gen}
The final checkpoints of the stage-2 and stage-3 runs were evaluated on 1-1 and the unseen 1-2, 30
episodes per checkpoint, mode and level, with the same perturbations and references (@tbl:gen).
<!-- src: S4 protocol; summary.json args of all jobs; S3p section 3 -->

Table: Stage 4: mean max-x on 1-1 and 1-2 (final checkpoints, 30 episodes; mean ± std over 3 seeds;
references = one 30-episode run). The shaped agents are in the stage-4 report. Ratio = 1-2 mean / 1-1 mean. The 7-action DDQN is compared with random play over 7
actions (553.9). "x < 200" = share of 1-2 episodes that end before the first Goomba pair. {#tbl:gen}

| Group | 1-1 | 1-2 | Ratio | 1-2 − rand. | x < 200 |
|---|---|---|---|---|---|
| DDQN | 1122.1 ± 19.2 | 447.5 ± 95.3 | 0.40 | −200.7 | 0.42 |
| PPO top | 753.8 ± 311.3 | 390.4 ± 0.4 | 0.52 | −257.8 | 0.53 |
| PPO sampled | 853.4 ± 75.5 | **573.5 ± 66.1** | 0.67 | −74.7 | 0.30 |
| DDQN 7 act. | **1559.5 ± 87.6** | 364.9 ± 149.0 | 0.23 | −189.0 | 0.50 |
| Random | 844.6 | 648.2 | 0.77 | 0 | 0.23 |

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

## Novelty: training for transfer and PPO's collapse (stage 6) {#sec:res-novelty}
The studies of @sec:novelty-method use 3 seeds × 1M steps each; per-seed results and a figure are in the stage-6 report.

**Novelty B: reward normalisation fixes PPO.** At scale 1.0 it lifts PPO's 1-1 score from 637.5 to **1863.2 ± 293.3**,
ahead of the main PPO (+1070.0) and DDQN (+687.3 [+395.1, +934.5]) with every seed.
It is also stable (KL at most 0.009, entropy at least 0.14 nats). Switching advantage normalisation off has no detectable
effect (689.2), so the collapse is a reward-scale problem; whether adaptivity or just another scale fixes it was not tested.
<!-- src: S6 section 1; stats.json contrasts_1-1 B1, B1', ctx (ci95_unpaired), runs ppo_nr last3_eval_flags
8 / 12 / 3; ppo_nr per_seed 1964.1 / 2092.7 / 1532.8 vs ddqn_7act 1624.8 / 1569.9 / 1403.9;
KL / entropy: progress.csv of s6_ppo_nr_s0-2, comms 2026-11-26_stage6-and-ppo-tuning/run-records, recomputed 2026-12-08 -->

**It does not transfer:** on 1-2 it is below random with every seed, top action (367.6) and sampled (512.2).
<!-- src: S6 section 1 (1-1 -> 1-2); stats.json stage4 "ppo_nr | ..." (1-2_minus_random_ci95, ratio_of_means),
contrasts_stage4 "B1' ppo_nr top action - ddqn_base | 1-2" (ci95_unpaired) -->

**Novelty A: perturbations cost 1-1 skill.** Augmentation, random starts and sticky actions each lower DDQN's 1-1
score by 314–408. Only all three together may help on 1-2 (584.0, still below random; +136.6, paired CI [+40.4, +224.3], unpaired [−35.4, +307.9]): suggestive, not shown.
<!-- src: S6 section 2; stats.json contrasts_1-1 "A ..." (-313.8 to -407.6), runs vs ddqn_base min 1077.2;
contrasts_stage4 "A ... | 1-2" (-83.1 to +27.7), "A4 ddqn_all - ddqn_base | 1-2"; stage4 "ddqn_all | greedy" -->

## Later settings and longer training {#sec:res-later}
We then tested stronger settings of both algorithms.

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
| PPO, $\gamma$ = 0.9, minibatch 128 | 1M | **1922.1 ± 179.8** | 22 / 90 | 412 |
| PPO, main settings | 5M | 1904.7 ± 246.1 | 27 / 90 | – |
| PPO, trained on six levels | 3M | 1774.0 ± 209.0 | 20 / 90 | 448 |

<!-- src: experiments/stage-6-novelty/2026-11-30_node-groups-1-3 and 2026-11-30_node-follow-ups;
stage-3-reward-shaping/2026-11-28_node-tuning; stage-2-dqn-vs-ppo/2026-11-27_node-5M (README tables);
412 = ppo_g09_lr2.5e-4_mb128 stage-4 evaluation -->

- **The discount matters most for PPO.** $\gamma$ = 0.9 beats 0.99 in all six learning-rate × minibatch
  settings, by 263 to 1101. The best cell is the best of 12, so its score is optimistic.
- **On fresh seeds the two algorithms tie.** We retrained the three best agents on five new seeds (20–24): PPO with $\gamma$ = 0.9
  scores 1734.7 ± 64.2, normalised PPO 1723.8 ± 275.3 and 3-step dueling DDQN 1774.9 ± 87.9.
  <!-- src: comms alon/comms/to-baruh/2026-12-09T1242_batch1-results.md (training score, last 3 evaluations, 5 seeds each) -->
- **Three-step returns [@sutton2018, ch. 7] matter most for DDQN** (1677.5 ± 365.9 alone, rerun 848.7); dueling
  [@wang2016] alone stays within the noise (940.2 ± 78.2).
- **Training length matters.** In the 5M-step runs both start level at 1M (849 DDQN, 810 PPO) and about double by 5M (PPO +197, within its seed spread).
- **Nothing transfers to 1-2,** not even from six training levels, one of them underground.

## Our innovation: changing the state {#sec:res-innovation}
All agents above see four gray frames. From one exact game state, two actions lead to at most two next
states, yet the agent must find this structure in 28,224 pixels. We therefore changed what the agent
sees; unless stated, training and evaluation stay as in @sec:eval.

**Looks or layout?** We replayed 1-1 with a black sky: same layout and physics, new look. Four of five
agent groups fell to about random play (844.6) or below, for example the main DDQN from 1122 to 546 and PPO
with $\gamma$ = 0.9 from 1912 to 775. Normalised PPO fell less (1740 to 1206), yet scores only 368 on 1-2, so the look does not explain the whole gap.
<!-- src: experiments/stage-7-innovation/2026-12-07_b0-recolor/README.md -->

**Predicting the next state.** An encoder learned to predict its own next code from the current code and
the action (self-predictive representations [@schwarzer2021], with variance and covariance
terms against collapse [@bardes2022]). We froze it, and normalised PPO learned from its 32
numbers. Controls: an autoencoder that redraws the picture, as in world models [@ha2018], and a random encoder (three encoders of each kind, three PPO seeds each). On 1-1
(final networks, top action / sampled) the next-state code scores 1686 ± 351 / **1653 ± 216**, the random code 1588 ± 231 / 1379 ± 184 and the
autoencoder 1523 ± 202 / 1399 ± 127; the picture (three networks) gets **1872 ± 130** / 1534 ± 104. So the next-state code is the best
small code on average and finishes most often (59 of 270 games, against 25 and 19), but the spread is large and it does not transfer (276 / 379 on 1-2).
<!-- src: experiments/stage-7-innovation/2026-12-08_b2-encoders/README.md, section added 2026-12-09 (9 networks per kind).
The first report, 1862 for the next-state code, came from the luckiest of the three encoders. -->

**Planning on a small state space.** Without a network, we grouped game-memory states (position, speed,
jump, nearest enemy) into cells, counted which cell follows which during 1M steps of play, and solved the
table by value iteration. With coarse cells an action leads to about 4 next cells and the plan scores
485, below random; medium cells (2.9–3.0) reach 2349 and fine cells (2.3–2.4) **2606 ± 40**, finishing
57 of 90 episodes. The closer a state comes to one next state per action, the better the plan. It reads game memory and
memorises 1-1, so it is not a fair race against the pixel agents.
<!-- src: experiments/stage-7-innovation/2026-12-08_b4-exact-solver/README.md -->

**Many levels, and a map instead of the picture.** To test generalization properly we split the game before any result: 22
training levels (1-1, 1-2 and 1-3 among them) and 7 test levels (2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1). Normalised PPO trained for 10M steps with 7 actions, and a
control got the same training on 1-1 only. We also replaced the picture by a 13 × 16 map of objects (empty, solid, enemy, Mario)
read from game memory, which looks the same in every level.

Table: Training on many levels and reading a map (final networks, 30 games per level, mean ± std over 3 seeds). "Test levels" = mean over the 7 unseen
levels of distance divided by random play's with the same actions (DDQN 2, PPO 7, so compare ratios within an algorithm); 1.00 = random. {#tbl:levels}

| Agent | Sees | Trained on | 1-1 | Test levels |
|---|---|---|---|---|
| DDQN, 3-step + dueling, 1M steps | picture | 1-1 | 1471 ± 98 | – |
| DDQN, 3-step + dueling, 1M steps | map | 1-1 | 2264 ± 155 | 1.23 ± 0.07 |
| PPO, 10M steps (control) | picture | 1-1 | 2182 ± 229 | 1.07 ± 0.07 |
| PPO, 10M steps | picture | 22 levels | 2041 ± 64 | 1.21 ± 0.07 |
| PPO, 10M steps | colour picture | 22 levels | 2315 ± 341 | 1.22 ± 0.11 |
| PPO, 10M steps | map | 22 levels | **2576 ± 234** | **1.75 ± 0.16** |

<!-- src: experiments/stage-8-levels/2026-12-11_j2-j8-c1-scores, 2026-12-10_master-table; 1-1 of the 22-level agents: runs/stage-8-levels/master-table
(2109.4/1981.8/2031.0; 2699.7/2048.0/2198.6; 2492.7/2394.6/2840.7), control j8-metrics/one22 (2101.4/2439.8/2004.2); map DDQN: comms 2026-12-09T1243 -->

**On new levels the map helps more than the extra levels.** Among the agents trained on 22 levels, every map seed beats every picture seed. The 22 levels
alone are not proven to help: our rule, fixed beforehand, asked every 22-level seed to beat every control seed, and the weakest (1.131)
is just below the best control (1.138). Colour adds nothing clear. The map is
privileged information: it shows what a good state is worth, not that pixels cannot work.

**A language model edits the weights.** Following @takehi2026, a Claude model got our main DDQN (seed 0), a scoring tool and the rules
of the game in an isolated folder, and changed weights by hand, without gradients or a search over values. It chose its edits on practice games; the table shows 30 other games.

Table: Weight editing on 1-1 (mean over three attempts; gain per attempt over the unedited network, same 30 games). All attempts
start from one network, so they are not independent training seeds. {#tbl:wsp}

| Network | 1-1 | Gain per attempt | 1-2 | 1-3 |
|---|---|---|---|---|
| Unedited DDQN | 1105 | – | 502 | 374 |
| Edited by Opus 5.5 | 1277 | +131 / +202 / +183 | 510 | 403 |
| Edited by Fable 5.2 | **1433** | +429 / +208 / +350 | 484 | 558 |

<!-- src: experiments/stage-8-levels/2026-12-11_j2-j8-c1-scores, 2026-12-12_j3-fable-scores; gains from Alon's records on comms -->

Every attempt gained on 1-1, and none helped on 1-2. As a control we made 60 random edits per attempt that change the **same share of decisions**
(2–11%). Counting a short Fable pilot, the edits beat 418 of the 420 (Opus missed both), which gained −8 on average (all on the same 30 games). So which decisions change matters, not how many.
After 200k more training steps the edited network gave no proven head start.
<!-- src: experiments/stage-8-levels/2026-12-14_same-decisions-control, 2026-12-13_random-edit-sizes, 2026-12-11_j3-c3-scores -->

**A language model writes the whole network** that reads the object map (also an idea of @takehi2026). Every weight starts at 0, and the model writes them by hand, as readable rules such as "pit edge ahead: press jump". We fixed the bar beforehand: a three-rule network, also hand-written, that jumps at a wall, an enemy or a pit.

Table: Networks that read the object map (30 games per level and network). "New levels" = mean distance on the 7 test levels. {#tbl:zero}

| Network | Actions | 1-1 | New levels |
|---|---|---|---|
| Written by Fable 5.2 (3 attempts) | 2 | **2765 ± 255** | **783** |
| Three hand-written rules | 2 | 1891 | 713 |
| DDQN trained on 1-1 (3 seeds) | 2 | 2264 | 517 |
| Random play | 2 | 845 | 407 |
| Written by Opus 5.5 (2 attempts) | 12 | **3030** | 511 |
| Written by Fable 5.2 (3 attempts) | 12 | 2759 | 632 |
| Three hand-written rules | 12 | 1807 | **728** |
| DDQN trained on 1-1 (3 seeds) | 12 | 2651 | 487 |
| Random play | 12 | 561 | 285 |

<!-- src: experiments/stage-8-levels/2026-12-20_write-from-zero-three-attempts (2908.3 / 2470.4 / 2915.5; 849 / 748 / 752), 2026-12-18_fable-twelve-buttons,
2026-12-17_all-twelve-buttons; Opus: 3066.0 and 2994.0, new levels 504.0 and 518.4 (2026-12-21_opus-write-from-zero); Fable 12: 2609.2 / 2616.2 / 3051.2, three rules 12: 1807.4 / 727.6 (2026-12-23_twelve-button-combinations) -->

All eight finished attempts beat the bar (1891 with 2 actions, 1807 with 12) by more than two standard errors. The Fable networks with 2 actions finish 65 of 90 games, the
Opus networks 57 of 60. The Opus networks use the button "down" to enter a pipe that
skips about half of the level. One session wrote down where this pipe is and where it leads before it had seen a game, so the model knew the level from its own training; the other
planned it after its first 30 games. Our trained agents had no such knowledge.
A third Opus session and four more tries were stopped by the model's own safety filter before writing anything.
200k more training steps lowered all four hand-written networks we tried to 432–581 on 1-1. Fable's repair of a basic 12-action map DDQN (seed 0) passed two of three sessions (1267 → 2026, 2227). On our 32-number code, which tracks the camera rather than Mario, written networks beat random play (1998 against 561), provisionally: they replay a route from recorded codes; a black sky drops them to 458.
<!-- src: experiments/stage-8-levels/2026-12-23_twelve-button-combinations (J13 fm12-1..3, J14 zc12-1..3, then-training rows) -->

**All 12 actions.** We trained our main agents again with the environment's full list of 12 button choices. There is no general gain: on 1-1 the 3-step DDQN rose from 1471 to 2349,
the map DDQN from 2264 to 2651 and six-level PPO from 1616 to 1971, but most others scored lower. Pairing every input with every learner (63 runs), PPO on the map reached 2512, while all twelve table planners stayed near random play (533–742). On new levels the map agent trained on 22 levels stays our best trained agent (693, against 658 with 7 actions). For scale,
a team member with a keyboard averaged 1159 on 1-1 over 40 games, practice included and without the test's disturbances.
<!-- src: experiments/stage-8-levels/2026-12-17_all-twelve-buttons, 2026-12-19_human-baseline -->

**Separate goals.** We split the reward into parts that add up to it (staying alive, progress, points, a correction for the ±15 limit), learned one value per part [@sutton2011; @juozapaitis2019] and pressed the button with the best sum. A version with a squared loss led by 56 points on three seeds, but on five fresh seeds, the only ones that counted by a rule fixed beforehand, it was 17 points behind (SE 19): no gain.
<!-- src: experiments/stage-10-goals/2026-12-18_separate-goals, 2026-12-19_separate-goals-squared-loss, 2026-12-20_separate-goals-fresh-seeds -->
