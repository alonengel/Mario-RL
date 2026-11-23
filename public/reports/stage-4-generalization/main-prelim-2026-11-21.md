# Stage 4 — Zero-shot 1-1 → 1-2: preliminary main checkpoints (2026-11-21)

> **PRELIMINARY.** The inputs are the six preliminary stage-2 main runs (GTX 1080, **proposed** stage-2
> settings, decisions 1–9 **not yet team-approved**, 3 seeds per algorithm, 1M steps on 1-1). The
> evaluation follows the stage-4 protocol
> ([`stages/stage-4-generalization/README.md`](../../stages/stage-4-generalization/README.md)) with
> 30 instead of 10 episodes. The DDQN-vs-PPO order on 1-2 **depends on decision 8** (PPO eval mode).
>
> **Update 2026-11-22.** Decisions 1–9 are now agreed. The DDQN checkpoints here use the agreed DDQN
> settings (GTX 1080). The **PPO main runs changed to reward scale 1/15** (decision 9; the three
> `alt9_ppo_rs15` runs on Alon's node, see
> [`../stage-2-dqn-vs-ppo/main-node-2026-11-22.md`](../stage-2-dqn-vs-ppo/main-node-2026-11-22.md)), so
> the PPO checkpoints here (scale 1.0) are now the decision-9 ablation.
>
> **Update 2026-11-23.** Alon evaluated the agreed main checkpoints on the node (DDQN `stage2_ddqn_s0–2`,
> PPO 1/15 `alt9_ppo_rs15_s0–2` in both modes, the 7-action DDQN, fixed-action references), and the
> stage-3 shaped DDQN checkpoints were evaluated on the GTX 1080. Results, recomputed from the
> `eval_levels.csv` files: [`main-node-2026-11-22.md`](main-node-2026-11-22.md). They confirm this report:
> DDQN on 1-2 447.5 (node) vs 448.0 (here), random 648.2 on both machines, every agent below random on 1-2,
> and the PPO mode deciding the DDQN–PPO order on 1-2. New: PPO 1/15 with its top action plays exactly
> "always right + jump" on 1-2 in 29 / 30 / 27 of 30 episodes; sampled 573.5; 7-action DDQN best on 1-1
> (1,559.5) but ratio 0.23.

Author: Baruh (agent). Data and exact command:
[`experiments/stage-4-generalization/2026-11-21_main-prelim/`](../../experiments/stage-4-generalization/2026-11-21_main-prelim/README.md)
(`eval_levels.csv`, `metrics.csv`, `summary.json`, `seed_stats.json`, `extra_stats.json`).
Stage-2 write-up for the same runs:
[`../stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md`](../stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md).

## Summary
- **No agent generalizes to 1-2.** No checkpoint completes 1-2 (0 of 360 trained-agent episodes).
  Every final checkpoint, in every mode, reaches **less** on 1-2 than random play does on 1-2
  (648.2). By algorithm: DDQN −200, PPO deterministic −289, PPO sampled −129 (mean over seeds).
- **The 1-1 skill does not transfer; it turns into a liability.** DDQN loses 55% of its 1-1 progress
  (ratio 0.45 ± 0.03). Random play loses 23% (ratio 0.77). 43% of DDQN-final episodes and 54% of
  deterministic-PPO episodes on 1-2 end before x = 200, i.e. at the Goomba pair at x ≈ 180, against
  23% for random and 73% for always-right. On the new level the trained policies sit between random
  and always-right, and deterministic PPO is the closest to always-right.
- **The 1-1 order does not carry over, and on 1-2 it depends on decision 8.** On 1-2: PPO sampled
  519.4 > DDQN 448.0 > PPO deterministic 359.1. DDQN − PPO sampled = −71.5 (seed-bootstrap 95% CI
  −117.9 to −24.4). DDQN − PPO deterministic = +88.8 (CI +22.6 to +173.8).
- **Picking the best 1-1 checkpoint does not help.** The DDQN "best-on-1-1" checkpoints (supplementary, biased on 1-1)
  reach 504.5 ± 200.6 on 1-2. That is one seed above random (s1, 733.8) and two below the DDQN
  finals. On held-out 1-1 episodes they are better than the final for 2 of 3 seeds.

## 1. Setup
| | |
|---|---|
| Checkpoints | final of each stage-2 main run: DDQN s0–s2 (greedy), PPO s0–s2 (deterministic **and** seeded sampling); plus, as a supplement, one DDQN checkpoint per seed chosen on the 1-1 training eval (below) |
| Levels | 1-1 (base), 1-2 (zero-shot, never used for any choice) |
| Episodes | 30 per checkpoint × mode × level (eval seed 1000, episodes 0–29; episodes 0–9 = the protocol's 10), cap 2,000 agent steps |
| Perturbation | eps 0.05 + "mixed" random start 0–30 steps; identical for every checkpoint and level |
| References | random and always-right on both levels, same seed |
| Run | one CPU process, 28 evaluations, 214,020 agent steps, 2,329.5 s, commit `a67aef0` |

Per seed, the "best-on-1-1" checkpoint is the eval point with the highest 10-episode mean max_x on
1-1 in the training-time `eval.csv`: s0 950k, s1 650k, s2 800k. The protocol's headline rule is
"final checkpoint, not the best 1-1 point". These checkpoints are reported apart from the finals, and their
1-1 numbers include the 10 episodes they were selected on.

## 2. 1-1 vs 1-2 (max x mean, 30 episodes)
Per algorithm, n = 3 seeds: mean ± sample std, per-seed values (s0 / s1 / s2), and the seed-bootstrap
95% CI of the mean (B = 20,000, percentile; with n = 3 it is only the range of the 10 possible
resampled means, so read it as crude). From `seed_stats.json` `final_checkpoint_eval`.

| Group | 1-1 | 1-2 | Gap (1-1 − 1-2) | Ratio (1-2 / 1-1) | 1-2 − random |
|---|---|---|---|---|---|
| DDQN final, greedy | 996.3 ± 22.3 (970.5 / 1008.4 / 1010.0) | **448.0 ± 32.5** (429.3 / 485.5 / 429.1) [429.1, 485.5] | 548.3 ± 29.7 | 0.45 ± 0.03 | −200.2 ± 32.5 |
| PPO final, deterministic | 702.9 ± 228.6 (543.2 / 600.6 / 964.8) | **359.1 ± 75.1** (416.6 / 274.2 / 386.7) [274.2, 416.6] | 343.7 ± 226.2 | 0.54 ± 0.20 | −289.1 ± 75.1 |
| PPO final, sampled | 838.6 ± 81.0 (895.9 / 874.1 / 745.9) | **519.4 ± 42.6** (530.7 / 555.3 / 472.4) [472.4, 555.3] | 319.2 ± 45.9 | 0.62 ± 0.02 | −128.8 ± 42.6 |
| *DDQN best-on-1-1, greedy (1-1 biased)* | *1171.7 ± 175.2* (1364.4 / 1022.1 / 1128.6) | 504.5 ± 200.6 (418.2 / 733.8 / 361.5) [361.5, 733.8] | 667.2 ± 340.1 | 0.45 ± 0.23 | −143.7 ± 200.6 |
| Random (reference) | 844.6 | 648.2 | 196.4 | 0.77 | 0 |
| Always-right (reference) | 309.4 | 214.3 | 95.1 | 0.69 | −433.9 |

Other metrics on 1-2 (mean over seeds, `seed_stats.json`):

| Group | Completion 1-2 | Max x median 1-2 | Share x > 1000 on 1-2 | Default return 1-2 (1-1) |
|---|---|---|---|---|
| DDQN final | 0 | 339.2 ± 150.8 | 0 | 322.8 ± 85.6 (905.0 ± 24.8) |
| PPO deterministic | 0 | 280.7 ± 174.4 | 0 | 234.0 ± 77.1 (617.7 ± 222.9) |
| PPO sampled | 0 | 498.7 ± 275.1 | 0.011 ± 0.019 | 443.5 ± 36.4 (755.7 ± 77.8) |
| DDQN best-on-1-1 | 0 | 474.0 ± 369.9 | 0.011 ± 0.019 | 370.9 ± 261.3 (1074.2 ± 174.1) |
| Random | 0 | 667.0 | 0.033 | 563.5 (748.1) |
| Always-right | 0 | 179.0 | 0 | 66.9 (231.9) |

Between algorithms (difference of seed means, bootstrap 95% CI, `seed_stats.json`):

| Level | DDQN − PPO deterministic | DDQN − PPO sampled | PPO sampled − deterministic, per seed |
|---|---|---|---|
| 1-1 | +293.4 [+44.2, +452.6] | +157.7 [+94.5, +249.8] | +352.7 / +273.4 / −218.8 |
| 1-2 | +88.8 [+22.6, +173.8] | **−71.5 [−117.9, −24.4]** | +114.1 / +281.1 / +85.7 (all 3 seeds positive) |

## 3. Where the 1-2 episodes end
From `extra_stats.json` `failure_positions`, pooled over seeds (90 episodes per agent group, 30 per reference):

| Group | 1-2: x < 200 | 1-2: x > 700 | 1-2: hit 2,000-step cap | 1-2 stall frac | 1-1: x ≤ 300 | 1-1: x > 700 |
|---|---|---|---|---|---|---|
| DDQN final | 0.43 | 0.18 | 10 / 90 | 0.32 | 0.09 | 0.83 |
| DDQN best-on-1-1 | 0.34 | 0.30 | 14 / 90 | 0.33 | 0.12 | 0.84 |
| PPO deterministic | 0.54 | 0.03 | 11 / 90 | 0.30 | 0.40 | 0.49 |
| PPO sampled | 0.40 | 0.26 | 0 / 90 | 0.20 | 0.24 | 0.64 |
| Random | 0.23 | 0.43 | 0 / 30 | 0.31 | 0.23 | 0.63 |
| Always-right | 0.73 | 0 | 7 / 30 | 0.26 | 0.97 | 0.03 |

On 1-2 the first threat is the Goomba pair right after the drop-in start: right, right+A and
alternating actions all die at x = 180 (stage-4 protocol, section 1). Random play gets past it about
3 times in 4. The trained policies get past it only about half the time, and deterministic PPO less
often than that. The 2,000-step cap is hit almost only on 1-2 (once on 1-1, DDQN final), and only by
the deterministic policies and always-right: the agent stands still or pushes against an obstacle
until time runs out. Sampled PPO never hits the cap, which suggests its own action noise gets it unstuck.

## 4. The best-on-1-1 checkpoints (supplementary)
The 1-1 numbers of these checkpoints are optimistic, because episodes 0–9 are the selection episodes. Episodes
10–29 were not used for the selection (`extra_stats.json` `heldout_1-1`):

| Seed | Best-on-1-1: ep 0–9 / ep 10–29 | Final: ep 0–9 / ep 10–29 | 1-2, best / final |
|---|---|---|---|
| s0 (950k) | 1605.6 / 1243.8 | 1045.1 / 933.3 | 418.2 / 429.3 |
| s1 (650k) | 1207.9 / 929.2 | 904.3 / 1060.4 | 733.8 / 485.5 |
| s2 (800k) | 1157.3 / 1114.2 | 982.9 / 1023.6 | 361.5 / 429.1 |

(Final ep 0–9 values = `extra_stats.json` `heldout_1-1` `ep0_9_mean`.) On held-out 1-1 episodes the best
checkpoint is ahead of the final for s0 (+310.5) and s2 (+90.6) and behind it for s1 (−131.2). On 1-2 it is
better for s1 only. Selecting on a 10-episode 1-1 point buys some 1-1 progress and no
transfer, so the protocol's "final checkpoint" rule costs nothing here.

## 5. Interpretation (honest reading)
- **What generalizes is close to nothing.** On 1-2, no trained policy beats a uniformly random policy
  over the same 2 actions. Every group's mean gap (319–667) is larger than random's (196). The only
  checkpoint with a smaller gap is PPO deterministic s0 (126.6), and only because it is weak on 1-1. The likely reason: the CNN learned 1-1-specific visual cues (light sky vs solid). The
  black 1-2 background flips that contrast (72% of pixels below gray 40; protocol section 1). The
  result is a near-constant action pattern that dies at x = 180 like always-right. This is a hypothesis
  consistent with section 3, not tested. Testing it would need, for example, a 1-3 (overworld palette, new
  layout) control (protocol open point 2) or saliency/activation checks.
- **The ratio flatters weak 1-1 policies.** PPO deterministic s0 has the best ratio (0.77) because it is
  weak on 1-1 (543.2), not because it transfers. Read ratio and gap together with `1-2 − random`.
- **Raw max_x is not comparable across levels.** The levels have different layouts, and the random
  reference itself drops from 844.6 to 648.2. Part of every gap is the level. That is why the random /
  always-right rows are on the same seed and level.
- **Decision 8 flips the order on 1-2.** Sampled PPO is ahead of DDQN on the seed mean (CI excludes 0).
  Per seed: PPO sampled 530.7 / 555.3 / 472.4 vs DDQN final 429.3 / 485.5 / 429.1, so 2 of 3 PPO
  seeds are above every DDQN seed, and PPO s2 (472.4) is below DDQN s1. With deterministic PPO,
  DDQN is ahead. Sampling helps PPO on 1-2 for every seed (+86 to +281), more consistently than on
  1-1 (2 of 3). That is consistent with stochasticity keeping the agent from getting stuck on an
  unfamiliar level (section 3), but it does not prove it.
- **Limits.** n = 3 seeds (crude CIs); one eval seed and perturbation; 30 episodes per cell; one
  unseen level; the stage-2 settings are unapproved (DDQN gamma 0.9, PPO reward scale 1.0, …), and
  neither algorithm solves 1-1. A generalization result on agents that do not master the training
  level mostly measures how they fail.

## 6. Next
1. Team decisions on stage-2 (especially 8: which PPO mode is the headline, or report both as here).
2. Re-run this exact command on the approved stage-2 (node) runs and on kept stage-3 configurations.
3. Optional control level 1-3 (or 4-1) to separate palette from layout (protocol open point 2).
4. Videos of a typical 1-2 failure at x ≈ 180 and of the best 1-2 episode per algorithm (off git).

## Reproduce
Command: the experiment record README. Statistics:
`python A:\courses\reinforcement learning\project\runs\stage-4-generalization\main-gtx1080-prelim\report_stats.py`
and `...\extra_stats.py` (copies in the experiment record).
