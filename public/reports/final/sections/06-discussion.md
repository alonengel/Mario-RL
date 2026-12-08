# Discussion {#sec:discussion}

<!-- Rewritten 2026-11-22 (Baruh's agent); stage 3 and node stage 4 2026-11-23; PPO arm of stage 3 and
tightening 2026-11-24 (PAGE-PLAN.md); tuning and novelty A/B 2026-11-27. Numbers are those of @sec:results; sources as listed there
(S2 = stage-2 node report/record, S3m / S3p = stage-3 DDQN / PPO reports, S4 = stage-4 node report,
S3t = reports/stage-3-reward-shaping/tuning-2026-11-27.md, S6 = reports/stage-6-novelty/main-node-2026-11-27.md). -->

## Interpretation {#sec:disc-interp}
In the pre-registered comparison, Double DQN learns more of 1-1 than PPO within 1M agent steps, but
modestly: about 330 above random play, with no evaluation completion. The largest effects lie outside
the algorithm choice: reward normalisation for PPO (+1226 at scale 1.0) and the action set for DDQN
(+357 with 7 actions); DDQN's learning rate and batch size moved nothing detectably. PPO's discount (+263 to
+1101 at 0.9) and DDQN's 3-step returns (about +830) did (@tbl:all). Shaping gave
no detectable gain with 3 seeds for either algorithm; it mostly added a dense progress signal that the default reward already gives.
The most robust transfer finding is negative: no agent transfers its 1-1 skill to 1-2, and every
group mean is below random play there.
<!-- src: S2 summary; S2 section 2 (7 actions); S6 section 1 (H5 +1225.7); S3t findings; S3m summary;
S3p summary; S4 summary -->

## Why PPO underperforms here {#sec:disc-ppo}
- **Not the evaluation mode (decision 8):** sampled actions change PPO's score by −34.8 [−262.1,
  +161.5]. **Not a fixed reward scale (decision 9):** the Atari PPO settings assume rewards clipped
  to ±1 [@mnih2015; @raffin2020]; scaling by 1/15 removed the collapse and added about 156, but left
  DDQN 383 ahead. Adaptive reward normalisation instead puts PPO 687 above DDQN (@sec:disc-novelty).
  <!-- src: S2 sections 2 and 3; seed_stats.json differences; S6 contrasts_1-1 B1' (+687.3) -->
- **Discount mismatch (decision 2).** DDQN's $\gamma$ = 0.9 (horizon about 10 agent steps) suits
  the short-horizon problem of surviving the next Goomba better than PPO's 0.99; DDQN at 0.99 lost
  422 with every seed, and PPO at 0.9 later gained in all six settings tested (@sec:res-later).
  <!-- src: S2 section 2 decision 2 -->
- **Data reuse.** At 4M frames, against 40M for PPO on Atari [@schulman2017], DDQN replayed each
  transition about 10 times (330,000 updates of 32), PPO 4 times; at a small budget this reuse may
  count for more than PPO's parallelism.
  <!-- src: stage2_ddqn_s*/summary.json totals.updates = 330000 -->

## Generalization failure modes {#sec:disc-gen}
The 1-2 results fit the overfitting picture of @zhang2018 and @cobbe2019; one training level is the
smallest zero-shot case [@kirk2023]. 1-2 reverses 1-1's contrast (72% of its pixels are below gray
level 40), and it starts with a Goomba pair at x ≈ 180 that random play survives in about 3 of 4
episodes and the trained agents in only 47–70%. Top-action PPO, with either reward, plays one fixed
action there; the greedy DDQN policies get stuck (10–18 of 90 episodes reach the step cap), while
sampled PPO never does, consistent with action noise helping on unfamiliar states. The black-sky test (@sec:res-innovation)
separates look from layout: the look alone is often enough to break an agent. The ratio 1-2 / 1-1 flatters weak 1-1
policies, so we read it together with the difference to random play.
<!-- src: S4 section 5 (72% < gray 40); S4 table (x < 200: 0.30-0.53; cap: DDQN 18 / 10 / 14, PPO 0); S3p section 3 -->

## What the novelty experiments add {#sec:disc-novelty}
**PPO was limited mainly by its reward scale.** Mario's reward reaches ±15 per frame,
and a fixed 1/15 rescales once, whereas `VecNormalize` tracks the scale of the returns as they grow.
It beats our fixed 1/15, but whether adaptivity or simply a different effective scale is
responsible was not tested (no other fixed scale was run, and the normaliser's effective scale is not reported).
This supports the case for adaptive target normalisation (PopArt [@vanhasselt2016popart];
[@engstrom2020; @huang2022]) without testing PopArt itself, which normalises the value targets. It
qualifies RQ1: the pre-registered gap is to PPO with a fixed reward scale. **Perturbing one level bought
little transfer here:** each perturbation costs 1-1 skill, and only their combination may help on 1-2;
the diversity transfer needs [@cobbe2019; @kirk2023] did not come from these perturbations of one
level. As in stage 4, the best 1-1 agent keeps the smallest share of its 1-1 progress (ratio 0.21)
and is below random on 1-2.
<!-- src: S6 sections 1 and 2, Findings 2-4; stages/stage-3-reward-shaping/README.md (clip to [-15, +15] per frame);
stages/stage-6-novelty/README.md section 3 (VecNormalize, norm_reward only) -->

## What changing the state adds {#sec:disc-state}
How well an agent does on 1-1 depends on whether its state keeps what decides the next state. Both the
encoder and the planner improve when the state predicts its successor better, while redrawing
the picture is no better than a random code. None of this transferred: the encoder saw only 1-1, and on 1-2 its
prediction is worse than guessing that nothing changes.
<!-- src: stage-7-innovation/2026-12-08_b2-encoders (probe.json), 2026-12-08_b4-exact-solver -->

## Practical impact {#sec:impact}
The failures matter beyond games. A controller that scores well where it was trained can fall to the level
of random actions when only the lighting changes, so a robot or vehicle policy should be tested under changed
looks, against a random baseline, before it is trusted. Training only 75k weights on a frozen code is also
attractive where computing power is limited.

## Limitations and threats to validity {#sec:disc-limits}
- **Statistics.** With n = 3 seeds per arm the CIs are crude; only effects larger than about
  240–330 or a seed-by-seed ordering are robust [@henderson2018; @agarwal2021], so "no detectable
  difference" is not "no effect".
- **Hardware and seeds.** Before the MIOpen fix, same-seed reruns on the RX 7900 XTX shared a seed and
  their early training but not their results (@sec:repro); DDQN scored 157.7 lower on the GTX 1080,
  within that spread, so compared arms always ran on one GPU. Both stage-3 default arms are stage-2
  runs from another day and commit, as are the stage-6 baselines.
  The DDQN tuning seed 10 ran an older commit with resumes.
  <!-- src: S2 section 4; S3m Reproducibility; S6 Limits; S3t Limits -->
- **Scope.** One training and one test level, two actions, one life, one evaluation seed; in evaluation
  diversity comes only from ε and random starts, and in training only from novelty A's perturbations. Because
  no agent masters 1-1, the transfer test mostly measures *how* the agents fail.
- **Heuristics.** A non-potential-based term [@ng1999] can make giving up optimal (pilot), and the
  hacking heuristics, not re-tuned since, missed that collapse.

## Comparison with prior work {#sec:disc-prior}
There is no published number on our setup (@sec:bg-mario), and our budget is an order of magnitude
below the Atari literature, so partial progress without completion is expected. Following
@machado2018 and @agarwal2021 changes the conclusions: against the plain stage-1 floor (661.7) PPO's
793.2 would look like learning, against the protocol-matched floor (844.6) it does not.
<!-- src: S1; 05-results @tbl:stage2 -->
