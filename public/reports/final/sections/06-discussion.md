# Discussion {#sec:discussion}

<!-- Rewritten 2026-11-22 (Baruh's agent); stage 3 and node stage 4 2026-11-23; PPO arm of stage 3 and
tightening 2026-11-24 (PAGE-PLAN.md). Numbers are those of @sec:results; sources as listed there
(S2 = stage-2 node report/record, S3m / S3p = stage-3 DDQN / PPO reports, S4 = stage-4 node report). -->

## Interpretation {#sec:disc-interp}
Double DQN learns more of 1-1 than PPO within 1M agent steps, but modestly: about 330 above random
play, with no evaluation completion. The largest single effect is the action set
(+357 for DDQN with 7 actions), not the algorithm. Shaping gave no detectable gain with 3 seeds for
either algorithm; it mostly added a dense progress signal that the default reward already gives.
The most robust transfer finding is negative: no agent transfers its 1-1 skill to 1-2, and all of
them do worse than random play there.
<!-- src: S2 summary; S2 section 2 (7 actions); S3m summary; S3p summary; S4 summary -->

## Why PPO underperforms here {#sec:disc-ppo}
- **Not the evaluation mode (decision 8):** sampled actions change PPO's score by −34.8 [−262.1,
  +161.5]. **Not only the reward scale (decision 9):** the Atari PPO settings assume rewards clipped
  to ±1 [@mnih2015; @raffin2020]; scaling by 1/15 removed the collapse and added about 156, but DDQN
  stays 383 ahead. Reward and value normalisation matter for PPO [@engstrom2020; @huang2022].
  <!-- src: S2 sections 2 and 3; seed_stats.json differences -->
- **Discount mismatch (decision 2).** DDQN's $\gamma$ = 0.9 (horizon about 10 agent steps) suits
  the short-horizon problem of surviving the next Goomba better than PPO's 0.99; DDQN at 0.99 lost
  422 with every seed. We did not test PPO with a shorter horizon, so this remains a confound.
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
sampled PPO never does, consistent with action noise helping on unfamiliar states. A control level
such as 1-3 would separate palette from layout (untested). The ratio 1-2 / 1-1 flatters weak 1-1
policies, so we read it together with the difference to random play.
<!-- src: S4 section 5 (72% < gray 40); S4 table (x < 200: 0.30-0.53; cap: DDQN 18 / 10 / 14, PPO 0); S3p section 3 -->

## Limitations and threats to validity {#sec:disc-limits}
- **Statistics.** With n = 3 seeds per arm the CIs are crude; only effects larger than about
  240–330 or a seed-by-seed ordering are robust [@henderson2018; @agarwal2021], so "no detectable
  difference" is not "no effect".
- **Hardware and seeds.** Before the MIOpen fix, same-seed reruns on the RX 7900 XTX shared a seed and
  their early training but not their results (@sec:repro); DDQN scored 157.7 lower on the GTX 1080,
  within that spread, so compared arms always ran on one GPU. Both stage-3 default arms are stage-2
  runs from another day and commit.
  <!-- src: S2 section 4; S3m Reproducibility -->
- **Scope.** One training and one test level, two actions, one life, one evaluation seed; diversity
  comes only from ε and random starts (sticky actions [@machado2018] were a robustness check). Because
  no agent masters 1-1, the transfer test mostly measures *how* the agents fail.
- **Heuristics.** A non-potential-based term [@ng1999] can make giving up optimal (pilot), and the
  hacking heuristics, not re-tuned since, missed that collapse. The lr × batch tuning is still running.

## Comparison with prior work {#sec:disc-prior}
There is no published number on our setup (@sec:bg-mario), and our budget is an order of magnitude
below the Atari literature, so partial progress without completion is expected. Following
@machado2018 and @agarwal2021 changes the conclusions: against the plain stage-1 floor (661.7) PPO's
793.2 would look like learning, against the protocol-matched floor (844.6) it does not.
<!-- src: S1; 05-results @tbl:stage2 -->
