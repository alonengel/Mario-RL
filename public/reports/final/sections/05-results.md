# Results {#sec:results}

<!-- Rewritten 2026-11-22 (Baruh's agent); stage 2 updated the same day to the agreed settings and
the node main runs. Sources (every number below has a src comment):
  S1  experiments/stage-1-baseline/2026-11-19_baselines-1-1/ ; reports/stage-1-baseline/baselines-and-pilot.md
  S2  reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md ;
      experiments/stage-2-dqn-vs-ppo/2026-11-22_node-decisions/analysis/ (scores.csv, groups.csv,
      seed_stats.json, recomputed from the eval.csv of the runs in alon/compute/results/to-baruh/)
  S2g reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md ;
      experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/ (GTX 1080 replication)
  S3  reports/stage-3-reward-shaping/pilot-2026-11-20.md
  S4  reports/stage-4-generalization/main-prelim-2026-11-21.md ;
      experiments/stage-4-generalization/2026-11-21_main-prelim/ (eval_levels.csv, summary.json, seed_stats.json, extra_stats.json)
  FM  reports/final/figures/figures_manifest.json (numbers drawn in the make_figures.py figures) -->

All results are max-x (furthest x-position per episode) on 1-1 unless stated, given as
mean ± sample std over n = 3 seeds with seed-bootstrap 95% CIs in brackets (@sec:eval). The
stage-2 settings are the agreed ones (@tbl:hp). Stage 4 (@sec:res-gen) is still **preliminary**:
it evaluates the GTX 1080 checkpoints, whose PPO arm used reward scale 1.0.
<!-- src: S2 (bootstrap B = 10,000, rng seed 0) -->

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

- **Every DDQN seed is ahead of every PPO seed** (1077–1259 vs 636–1029), also against sampled
  PPO (+417.5 [+291.5, +543.5]). DDQN is 331 above random play; PPO is at the random level.
  No final-window evaluation episode reaches the flag; training episodes do 7 / 4 / 3 (DDQN) and
  3 / 5 / 4 times (PPO).
  <!-- src: S2 summary; seed_stats.json "ddqn_main - ppo_main_rs15_eval_sampled"; scores.csv train_flag_gets -->
- **Learning curves** (@fig:eval). DDQN's seed-mean evaluation curve is above PPO's at 19 of 20
  points (all but 50k); its evaluation mean first reaches 1,000 at 650k, 450k and 650k steps,
  PPO's only once (seed 1, 950k). PPO's top-action evaluation is less varied: 15 distinct episodes
  of 30 per seed, against 29–30 for DDQN.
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
approximate KL between successive policies was 0.87, 1.08 and 0.49 against a clip range of 0.1,
and the entropy reached 0.000–0.006 nats (ln 2 ≈ 0.69 is uniform). Seed 1 never recovered (955 of
976 updates below 0.1 nats). At 1/15 no seed collapsed (largest KL ≤ 0.037, entropy ≥ 0.35), and
the score rose from 637.5 to 793.2 (+155.7 [−67.9, +391.2]; higher for 2 of 3 seeds and at all 20
seed-mean evaluation points). DDQN is ahead at either scale (+538.4 over scale 1.0).
<!-- src: S2 section 3; seed_stats.json ppo_stability and differences -->

**Replication and cost.** On a GTX 1080 (PPO at scale 1.0) PPO agrees (641.7 vs 637.5), but DDQN
scores 1018.2 ± 115.2, 157.7 [23.6, 287.2] lower. Same-seed DDQN runs drift apart even on one GPU
(4 of 5 long pairs), so we read this as seed-level variation; every DDQN seed still beats every
scale-1.0 PPO seed on both GPUs. A PPO run costs about 4× less wall-clock time than a DDQN run
(1,831.0 vs 8,083.6 s on the RX 7900 XTX).
<!-- src: S2 section 4; S2g section 1; drift test as quoted in S2 section 4 -->
<!-- src: experiments/.../2026-11-22_node-decisions scores.csv wall_time_s (DDQN main 8,397.14 /
7,891.38 / 7,962.19; PPO 1/15 1,548.47 / 1,560.82 / 2,383.65) -->

## Reward shaping (stage 3, pilot only) {#sec:res-shaping}
Only a 100k-step PPO pilot exists, with 3 seeds per reward variant (@sec:reward-shaped). It cannot
rank the rewards. No evaluation episode completed the level. The pooled evaluation max-x was
523.7 ± 74.2 (default) vs 461.6 ± 111.0 (shaped), and the seed spread is as large as the
difference. Its one clear finding is a failure mode. Shaped seed 2 collapsed permanently into
"run right, never jump, die at x = 296", with entropy 0.000 from 19.5k steps on. Under the uncapped
stall term, a clock-out at the first pipe costs about −700. That makes dying early (+154) pay more
than progressing and then stalling (≈ −200), while the default reward ranks the two the other way
round (231 vs ≈ 270). The hacking heuristics did not flag this, because they look for *gaming* the
reward and this was *giving up*.
<!-- src: S3 summary, variant table, collapse observations -->

[[TBD: stage-3 main runs (default vs shaped, 3 seeds, 1M steps, with the decided stall term and
reward scale; DDQN shaped runs in progress), and the hyperparameter-tuning grid (not run).]] The planned tuning
grid is described in @sec:tuning.

## Zero-shot generalization 1-1 → 1-2 (stage 4) {#sec:res-gen}
**Preliminary.** The six final checkpoints of the GTX 1080 runs (agreed DDQN settings; PPO at reward
scale 1.0, now the ablation) were evaluated on 1-1 and on the unseen 1-2, with 30 episodes per
checkpoint, mode and level, using the same perturbations (@tbl:gen, @fig:gen). The same evaluation
of the PPO main checkpoints (scale 1/15) is pending [[TBD: stage 4 for the PPO 1/15 main
checkpoints (on the node)]].
<!-- src: S4 header update 2026-11-22 -->

Table: Stage 4: mean max-x on 1-1 and 1-2 (mean ± std over 3 seeds; references = one 30-episode
run). Ratio = 1-2 / 1-1, the mean of per-seed ratios. "Dies early" = share of 1-2 episodes ending
before x = 200. {#tbl:gen}

| Group | 1-1 | 1-2 | Gap | Ratio | 1-2 − random | Dies early |
|---|---|---|---|---|---|---|
| DDQN final (greedy) | 996.3 ± 22.3 | 448.0 ± 32.5 | 548.3 ± 29.7 | 0.45 ± 0.03 | −200.2 | 0.43 |
| PPO final, deterministic | 702.9 ± 228.6 | 359.1 ± 75.1 | 343.7 ± 226.2 | 0.54 ± 0.20 | −289.1 | 0.54 |
| PPO final, sampled | 838.6 ± 81.0 | 519.4 ± 42.6 | 319.2 ± 45.9 | 0.62 ± 0.02 | −128.8 | 0.40 |
| Random | 844.6 | 648.2 | 196.4 | 0.77 | 0 | 0.23 |
| Always-Right | 309.4 | 214.3 | 95.1 | 0.69 | −433.9 | 0.73 |

<!-- src: S4 section 2 table (seed_stats.json final_checkpoint_eval) and section 3 (extra_stats.json
failure_positions); figure values cross-checked against eval_levels.csv in FM fig_generalization -->

![Zero-shot transfer of the final GTX 1080 stage-2 checkpoints (PPO at reward scale 1.0). Mean max-x on the
training level 1-1 and the unseen 1-2. Agent bars = mean over 3 seeds, error bars = sample std over
seeds; reference bars = one 30-episode run. Dashed: random play on
1-2.](../figures/fig_generalization.png){#fig:gen width=60%}

- **No agent generalizes.** None of the 360 trained-agent episodes completes 1-2. On 1-2, every
  final checkpoint in every mode reaches less than random play does (648.2). DDQN keeps 45% of its
  1-1 progress, and random play keeps 77%.
  <!-- src: S4 summary -->
- **The failure point is the Goomba pair just after the start.** On 1-2, 43% of DDQN episodes and 54% of
  deterministic-PPO episodes end before x = 200, where this pair stands (x ≈ 180). Random play
  dies there in 23% of episodes and Always-Right in 73%. The trained policies sit between the two,
  and deterministic PPO is closest to Always-Right.
  <!-- src: S4 section 3 -->
- **Decision 8 flips the order on 1-2.** With sampled PPO, PPO is ahead of DDQN: 519.4 vs
  448.0, DDQN − PPO = −71.5 [−117.9, −24.4]. Sampling helps every PPO seed on 1-2 (+114.1, +281.1,
  +85.7). With deterministic PPO, DDQN is ahead (+88.8 [+22.6, +173.8]).
  <!-- src: S4 section 2, between-algorithm table -->
- **Choosing the best checkpoint on 1-1 does not help.** For each DDQN seed, the checkpoint with the
  best 1-1 evaluation point reaches 504.5 ± 200.6 on 1-2. That is above random for one seed only.
  <!-- src: S4 summary, section 4 -->
