# Results {#sec:results}

<!-- Rewritten 2026-11-22 (Baruh's agent) on the final preliminary data: 3 DDQN + 3 PPO seeds.
Sources (every number below has a src comment):
  S1  experiments/stage-1-baseline/2026-11-19_baselines-1-1/ ; reports/stage-1-baseline/baselines-and-pilot.md
  S2  reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md ;
      experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/ (analysis/comparison.csv, seed_stats.json)
  S3  reports/stage-3-reward-shaping/pilot-2026-11-20.md
  S4  reports/stage-4-generalization/main-prelim-2026-11-21.md ;
      experiments/stage-4-generalization/2026-11-21_main-prelim/ (eval_levels.csv, summary.json, seed_stats.json, extra_stats.json)
  FM  reports/final/figures/figures_manifest.json (numbers drawn in each figure; PPO progress.csv statistics) -->

> **Preliminary.** All stage-2 and stage-4 numbers come from runs with the *proposed* stage-2
> settings (@tbl:hp), on one GTX 1080. The team has not yet approved stage-2 decisions 1–9,
> especially decision 2 (DDQN $\gamma$ = 0.9 vs PPO 0.99), 8 (PPO evaluation mode) and 9 (PPO reward
> scale 1.0). PPO is therefore reported in both evaluation modes. [[TBD: team approval of stage-2
> decisions 1–9, or reruns of the affected arm.]]

All results are max-x (furthest x-position per episode) on 1-1 unless stated, given as
mean ± sample std over n = 3 seeds with seed-bootstrap 95% CIs in brackets (@sec:eval).
<!-- src: S2 section 1 (bootstrap method) -->

## The non-learning floor {#sec:res-floor}
No non-learning policy completes 1-1. Random play reaches a mean max-x of 661.7 over 90 plain
episodes, and Always-Right dies at the first Goomba (x = 296) every time. The evaluation protocol
adds ε-actions and random starts (@sec:eval), which raises both references to **844.6** (random)
and **309.4** (Always-Right) over 30 episodes. Learned agents are always compared with the
reference measured under the *same* protocol.
<!-- src: S1 (661.7 pooled 3x30, 296); S2 section 4 / S4 summary.json references (844.57, 309.4) -->

## Double DQN vs PPO on 1-1 (stage 2) {#sec:res-stage2}
@tbl:stage2 gives the protocol's final number, which pools the last three evaluation points
(30 episodes per seed). It also gives a separate 30-episode re-evaluation of each final checkpoint,
which is the only place where PPO is also evaluated with sampled actions.

Table: Stage 2, 1-1, 1M agent steps: mean max-x per seed. "Last 3" = protocol final number
(greedy DDQN, deterministic PPO). "Final ckpt" = final checkpoint, 30 episodes, same eval seed. {#tbl:stage2}

| Seed | DDQN last 3 | PPO det. last 3 | DDQN final ckpt | PPO det. final ckpt | PPO sampled final ckpt |
|---|---|---|---|---|---|
| 0 | 1147.6 | 545.7 | 970.5 | 543.2 | 895.9 |
| 1 | 980.0 | 624.0 | 1008.4 | 600.6 | 874.1 |
| 2 | 926.8 | 755.3 | 1010.0 | 964.8 | 745.9 |
| Mean ± std | **1018.2 ± 115.2** | **641.7 ± 105.9** | 996.3 ± 22.3 | 702.9 ± 228.6 | 838.6 ± 81.0 |
| 95% CI | [926.8, 1147.6] | [545.7, 755.3] | [970.5, 1010.0] | [543.2, 964.8] | [745.9, 895.9] |
| DDQN − PPO | | **+376.5 [+233.0, +519.9]** | | +293.4 [+44.2, +452.6] | +157.7 [+94.5, +249.8] |
| vs random 844.6 | +173.6 | −202.9 | +151.7 | −141.7 | −5.9 |

<!-- src: S2 tables in sections 1 and 2; experiments/stage-2-.../analysis/comparison.csv and seed_stats.json;
S4 seed_stats.json final_checkpoint_eval. "vs random" for last 3 = 1018.2-844.6 / 641.7-844.6 -->

- **Every DDQN seed is ahead of every PPO seed** under the protocol (927–1148 vs 546–755). DDQN
  stays ahead with either PPO mode. With sampled PPO, the gap on the final checkpoints roughly
  halves (+157.7), and PPO sits at the random level.
  <!-- src: S2 summary + section 2 -->
- **Decision 8 changes PPO's number, but not in one direction.** Going from deterministic to sampled
  evaluation changes the three seeds by +352.7, +273.4 and −218.8. PPO s2's deterministic policy is
  the best PPO policy on 1-1 (964.8). The deterministic numbers are also more spread out over seeds
  (std 228.6 vs 81.0), and their episodes are less diverse: 15 of 30 distinct episodes for PPO s0
  and s1, against 25–29 for DDQN.
  <!-- src: S2 section 2 and section 1 table (distinct eps); S4 seed_stats.json -->
- **Neither algorithm solves 1-1.** Only one evaluation episode in the final windows reaches the flag
  (DDQN s0, 1 of 30). The training runs reach the flag 2 / 2 / 0 times (DDQN) and 1 / 0 / 0 times (PPO).
  <!-- src: S2 summary -->

![Evaluation mean max-x every 50k agent steps (10 episodes per point; greedy DDQN, deterministic
PPO). Line = seed mean, band = min–max over 3 seeds; shaded = final window. Reference lines use the
same protocol.](../figures/fig_eval_curves.png){#fig:eval width=60%}

![Training-episode max-x (100-episode moving mean) under the behaviour policies (ε-greedy DDQN,
sampled PPO). Line = seed mean, band = min–max over 3 seeds. Dashed line: random floor of
plain (unperturbed) episodes.](../figures/fig_learning_curves.png){#fig:learning width=60%}

**Learning curves.** In evaluation (@fig:eval), the min–max seed bands still overlap at 9 of the
20 evaluation points (50k–200k, 550k–650k, 850k and 950k). DDQN's band lies fully above PPO's at
the other 11, including 700k–800k and the final 1M point. DDQN's evaluation mean first reaches 1,000 at 250k, 650k and 750k steps. PPO's
never does within 1M steps, so its sample efficiency on this measure is censored at the budget.
Single points are noisy: DDQN s0's crossing at 250k is one high point.
The training curves (@fig:learning) are much closer. Over the last 100 training episodes, DDQN
reaches 1006.1 ± 49.3 and PPO 880.9 ± 51.5. PPO's stochastic training policy therefore makes more
progress than its deterministic evaluation shows (641.7).
<!-- src: S2 section 3 (first >= 1000 at; last-100 training); FM fig_learning_curves numbers.
Band overlap recomputed 2026-11-22 from the stage-2 record's eval.csv (per-point seed means, PPO
steps aligned to the nearest 50k); S2 section 3's "separates after ~600k" is too coarse. -->

**PPO stability and cost.** At the unscaled reward, every PPO seed briefly became almost
deterministic early in training. The largest approximate KL between successive policies was 1.09, 0.66 and
3.88, against a clip range of 0.1. The entropy minimum was ≤ 3.7 × 10⁻³ nats (ln 2 ≈ 0.69 is
uniform), and the median value loss was 2,495–2,797. All three seeds recovered and ended at entropy
0.46–0.57. In wall-clock time, PPO was about 7× cheaper: 1,883 ± 375 s per run against
13,157 ± 325 s for DDQN, evaluation included.
<!-- src: FM fig_ppo_stability numbers (from runs/.../ppo_default_1-1_s*/progress.csv); S2 section 5 -->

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
reward scale), and the hyperparameter-tuning grid. Neither has been run.]] The planned tuning
grid is described in @sec:tuning.

## Zero-shot generalization 1-1 → 1-2 (stage 4) {#sec:res-gen}
The six final stage-2 checkpoints were evaluated on 1-1 and on the unseen 1-2, with 30 episodes per
checkpoint, mode and level, using the same perturbations (@tbl:gen, @fig:gen).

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

![Zero-shot transfer of the final stage-2 checkpoints (preliminary settings). Mean max-x on the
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
