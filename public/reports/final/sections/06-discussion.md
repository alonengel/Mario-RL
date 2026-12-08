# Discussion {#sec:discussion}

<!-- Rewritten 2026-11-22 (Baruh's agent); stage 3 and node stage 4 2026-11-23; PPO arm of stage 3 and
tightening 2026-11-24 (PAGE-PLAN.md); tuning and novelty A/B 2026-11-27. Numbers are those of @sec:results; sources as listed there
(S2 = stage-2 node report/record, S3m / S3p = stage-3 DDQN / PPO reports, S4 = stage-4 node report,
S3t = reports/stage-3-reward-shaping/tuning-2026-11-27.md, S6 = reports/stage-6-novelty/main-node-2026-11-27.md). -->

## Interpretation {#sec:disc-interp}
In the main comparison, Double DQN learns more of 1-1 than PPO within 1M agent steps, about 330 above random play.
The largest effects lie outside the algorithm choice: reward normalisation (+1226) and the discount (+263 to +1101) for PPO,
3-step returns (about +830) and 7 actions (+357) for DDQN (@tbl:all). Reward shaping gave no detectable
gain. The most robust finding on transfer is negative: every group mean is below random play on 1-2.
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
- **Data reuse.** DDQN replayed each transition about 10 times, PPO 4 times, which may count at a small budget.
  <!-- src: stage2_ddqn_s*/summary.json totals.updates = 330000 -->

## Generalization failure modes {#sec:disc-gen}
The 1-2 results fit the overfitting picture of @zhang2018 and @cobbe2019. 1-2 reverses 1-1's contrast and starts
with a Goomba pair that random play survives in about 3 of 4 episodes, the trained agents in 47–70%. Top-action
PPO plays one fixed action there and greedy DDQN sometimes gets stuck; sampled PPO never does.
The black-sky test (@sec:res-innovation) shows that the look alone is often enough to break an agent. The ratio
1-2 / 1-1 flatters weak policies, so we read it with the difference to random play.
<!-- src: S4 section 5 (72% < gray 40); S4 table (x < 200: 0.30-0.53; cap: DDQN 18 / 10 / 14, PPO 0); S3p section 3 -->

## What the novelty experiments add {#sec:disc-novelty}
**The main PPO was limited by its reward scale and discount.** Mario's reward reaches ±15 per frame; a fixed 1/15
rescales once, whereas reward normalisation tracks the returns as they grow, which supports adaptive
normalisation (PopArt [@vanhasselt2016popart]; [@engstrom2020; @huang2022]) without testing PopArt itself.
**Perturbing one level bought little transfer:** the diversity transfer needs [@cobbe2019; @kirk2023] did not
come from variations of 1-1, nor from six training levels.
<!-- src: S6 sections 1 and 2, Findings 2-4; stages/stage-3-reward-shaping/README.md (clip to [-15, +15] per frame);
stages/stage-6-novelty/README.md section 3 (VecNormalize, norm_reward only) -->

## What changing the state adds {#sec:disc-state}
On 1-1, states that make the next state predictable did better: the next-state code beat the other codes, and
finer cells beat coarse ones. Redrawing the picture was no better than a random code. None of this transferred: the
encoder saw only 1-1, and on 1-2 its prediction is worse than guessing that nothing changes.
<!-- src: stage-7-innovation/2026-12-08_b2-encoders (probe.json), 2026-12-08_b4-exact-solver -->

## Practical impact {#sec:impact}
The failures matter beyond games. A controller that scores well where it was trained can fall to the level
of random actions when only the colours around it change, so a robot or vehicle policy should be tested under changed
looks, against a random baseline, before it is trusted. Training only 75k weights on a frozen code is also
attractive where computing power is limited.

## Limitations and threats to validity {#sec:disc-limits}
- **Statistics.** With n = 3 seeds per arm the CIs are crude; only effects larger than about
  240–330 or a seed-by-seed ordering are robust [@henderson2018; @agarwal2021], so "no detectable
  difference" is not "no effect".
- **Hardware and seeds.** Before the MIOpen fix, same-seed reruns on the RX 7900 XTX differed (@sec:repro), and DDQN's
  main score (1175.9) looks high: the rerun gave 848.7 and 13 earlier runs average 1013.8. Compared arms ran on one GPU, but some
  baselines come from another day and commit.
  <!-- src: S2 section 4; S3m Reproducibility; S6 Limits; S3t Limits -->
- **Scope.** Mostly one training and one test level, two actions and one evaluation seed. The exact planner reads
  game memory, so it is not comparable with the pixel agents.

## Comparison with prior work {#sec:disc-prior}
There is no published number on our setup (@sec:bg-mario). Following @machado2018 and @agarwal2021 changes the
conclusions: PPO's 793.2 looks like learning against plain random play (661.7), but not against the matched floor (844.6).
<!-- src: S1; 05-results @tbl:stage2 -->
