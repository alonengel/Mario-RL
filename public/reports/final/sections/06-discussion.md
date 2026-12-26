# Discussion {#sec:discussion}

<!-- Rewritten 2026-11-22 (Baruh's agent); stage 3 and node stage 4 2026-11-23; PPO arm of stage 3 and
tightening 2026-11-24 (PAGE-PLAN.md); tuning and novelty A/B 2026-11-27. Numbers are those of @sec:results; sources as listed there
(S2 = stage-2 node report/record, S3m / S3p = stage-3 DDQN / PPO reports, S4 = stage-4 node report,
S3t = reports/stage-3-reward-shaping/tuning-2026-11-27.md, S6 = reports/stage-6-novelty/main-node-2026-11-27.md). -->

## Interpretation {#sec:disc-interp}
In the main comparison, DDQN learns more of 1-1 than PPO within 1M agent steps, about 330 above random.
The largest effects lie outside the algorithm: reward normalisation (+1226) and the discount (+263 to +1101) for PPO,
3-step returns (about +830 over the same-code rerun) and 7 actions (+357) for DDQN (@tbl:alts, @sec:res-later). Reward shaping gave no detectable
gain. The most robust transfer finding is negative: with two or seven actions, trained on 1-1 or on up to six levels, every group mean is below random on 1-2.
<!-- src: S2 summary; S2 section 2 (7 actions); S6 section 1 (H5 +1225.7); S3t findings; S3m summary;
S3p summary; S4 summary -->

## Why PPO underperforms here {#sec:disc-ppo}
- **Reward scale.** The Atari PPO settings assume rewards clipped to ±1 [@mnih2015; @raffin2020]. Scaling by 1/15
  removed the collapse but left DDQN 383 ahead; adaptive normalisation puts PPO 687 above DDQN. The evaluation mode
  is not the reason: sampled actions change PPO's score by only −34.8.
  <!-- src: S2 sections 2 and 3; seed_stats.json differences; S6 contrasts_1-1 B1' (+687.3) -->
- **Discount mismatch.** DDQN's $\gamma$ = 0.9 (horizon about 10 agent steps) suits
  the short-horizon problem of surviving the next Goomba better than PPO's 0.99; DDQN at 0.99 lost
  422 with every seed, and PPO at 0.9 later gained in all six settings tested (@sec:res-later).
  <!-- src: S2 section 2 decision 2 -->

## Generalization failure modes {#sec:disc-gen}
The 1-2 results fit the overfitting picture of @zhang2018 and @cobbe2019. 1-2 reverses 1-1's contrast and starts
with a Goomba pair that random play survives in about 3 of 4 episodes, the trained agents in 47–70%.
The black-sky test (@sec:res-innovation) shows the look alone often breaks an agent.
<!-- src: S4 section 5 (72% < gray 40); S4 table (x < 200: 0.30-0.53; cap: DDQN 18 / 10 / 14, PPO 0); S3p section 3 -->

## What the novelty experiments add {#sec:disc-novelty}
**The main PPO was limited by its reward scale and discount.** A fixed 1/15 rescales once, whereas reward normalisation tracks
returns as they grow, which fits adaptive normalisation (PopArt [@vanhasselt2016popart]; [@engstrom2020; @huang2022]), though we did not test adaptivity itself.
**Perturbing one level bought little transfer:** the diversity transfer needs [@cobbe2019; @kirk2023] did not
come from variations of 1-1, nor from six training levels; with 22 it was still not proven (@tbl:levels).
<!-- src: S6 sections 1 and 2, Findings 2-4; stages/stage-3-reward-shaping/README.md (clip to [-15, +15] per frame);
stages/stage-6-novelty/README.md section 3 (VecNormalize, norm_reward only) -->

## What changing the state adds {#sec:disc-state}
On 1-1 the next-state code was the best small code on average, though not better than the picture, and finer cells beat coarse ones. On unseen levels the object map
helped most: it looks the same in every palette. A high score on 1-1 does not
promise transfer: the Opus networks are our best there, but Fable's go further on new levels (632 against 511).
<!-- src: stage-7-innovation/2026-12-08_b2-encoders (probe.json), 2026-12-08_b4-exact-solver;
stage-8-levels/2026-12-21_opus-write-from-zero, 2026-12-23_twelve-button-combinations -->

## Practical impact {#sec:impact}
Beyond games, a controller that scores well where it was trained can fall to the level
of random actions when only the colours around it change, so a robot or vehicle policy should be tested under changed
looks, against a random baseline, before it is trusted.

## Limitations and threats to validity {#sec:disc-limits}
- **Statistics.** With 3 seeds per arm the CIs are crude; only effects above about
  240–330 or a seed-by-seed ordering are robust [@henderson2018; @agarwal2021], so "no detectable
  difference" is not "no effect". The separate-goals test shows the reverse: a three-seed lead vanished on five fresh seeds.
- **Hardware and seeds.** Before the MIOpen fix, same-seed reruns differed (@sec:repro). DDQN's
  1175.9 looks high (rerun: 848.7; mean of 13 earlier runs: 1013.8). Compared arms shared a GPU, except
  the 22-level map and control arms (@tbl:levels); some baselines come from another day and commit.
  <!-- src: S2 section 4; S3m Reproducibility; S6 Limits; S3t Limits; stage-8-levels/2026-12-11_j2-j8-c1-scores Limits -->
- **Scope and selection.** Most studies use one training level, two actions and one evaluation seed. The exact planner and
  map agents read game memory, so they are not comparable with pixel agents. Opus knew 1-1's warp pipe from training; the best PPO cell is
  best-of-12; weight edits share one network and 30 games.
  <!-- src: stage-8-levels/2026-12-21_opus-write-from-zero (Prior knowledge); stage-3-reward-shaping/2026-11-28_node-tuning; tbl:wsp caption -->
