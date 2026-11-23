# Discussion {#sec:discussion}

<!-- Rewritten 2026-11-22 (Baruh's agent); updated the same day to the agreed stage-2 settings and the
node main runs. Numbers are those of @sec:results; sources as listed there (S2 = stage-2 node report/
record, S2g = GTX 1080 replication, S3 = stage-3 pilot report, S4 = stage-4 prelim report/record,
FM = figures_manifest.json). Stage-4 statements are conditional on the GTX 1080 checkpoints. -->

## Interpretation {#sec:disc-interp}
With the agreed settings, Double DQN learns more of 1-1 than PPO within 1M agent steps. All three
DDQN seeds are above all three PPO seeds, in both PPO evaluation modes and at both PPO reward
scales, and the ordering also holds on a second GPU. In absolute terms the result is modest: DDQN
is about 330 above random play under the same protocol, PPO is at the random level, and neither
algorithm completes the level in evaluation. The largest single effect we found is not the
algorithm but the action set (+357 for DDQN with 7 actions). The most robust finding of the
transfer test is negative: none of the tested agents transfers its 1-1 skill to 1-2, and on the
new level all of them do worse than random play.
<!-- src: S2 summary; S2 section 2 (7 actions); S4 summary -->

## Why PPO underperforms here {#sec:disc-ppo}
The decision tests rule out two candidate causes and leave two.

- **Not the evaluation mode (decision 8).** PPO is trained with sampled actions but scored with its
  top action. Re-evaluating the same checkpoints with sampled actions changes the score by −34.8
  (CI [−262.1, +161.5]) and leaves DDQN ahead by 417.5. The top-action policy is, however, less
  varied: 15 distinct episodes of 30 per seed, against 29–30 for DDQN.
  <!-- src: S2 section 2 decision 8; scores.csv distinct_of_30 -->
- **Not only the reward scale (decision 9).** The Atari PPO settings assume rewards clipped to ±1
  [@mnih2015; @raffin2020]; our returns are in the hundreds to thousands, and at that scale every
  PPO seed collapsed early. Scaling by 1/15 removed the collapse and added about 156, but DDQN
  stays 383 ahead. Reward and value normalisation are known to matter for PPO
  [@engstrom2020; @huang2022]; DDQN's Huber loss bounds its gradients instead.
  <!-- src: S2 section 3; seed_stats.json differences -->
- **Discount mismatch (decision 2).** DDQN uses $\gamma$ = 0.9 (an effective horizon of about 10
  agent steps) and PPO 0.99 (about 100) (@sec:objective). Surviving the next Goomba is a
  short-horizon problem. The test with DDQN at 0.99 supports this direction: it lost 422 points
  with every seed. We did not test PPO with a shorter horizon, so this remains a confound by design.
  <!-- src: S2 section 2 decision 2 -->
- **Budget and data reuse.** 1M agent steps are 4M frames, against 40M for PPO
  [@schulman2017] and 50M for DQN [@mnih2015] on Atari. DDQN made 330,000 updates of 32 samples,
  so each transition was replayed about 10 times. PPO used each transition for 4 epochs and then
  discarded it. At a small budget, the off-policy reuse may count for more than PPO's parallelism.
  PPO is the cheaper choice per wall-clock hour (about 4× faster on our GPU), and with the same
  wall time it could have used several times more steps.
  <!-- src: stage2_ddqn_s*/summary.json totals.updates = 330000; S2 / 05-results "Cost" -->

## Generalization failure modes {#sec:disc-gen}
The 1-2 results fit the overfitting picture of @zhang2018 and @cobbe2019. One training level is the
smallest case of the zero-shot setting [@kirk2023], and it gives no transfer. Two features of 1-2
explain the failure pattern we see:

- **Dark background.** 1-1 has a light sky. In 1-2, 72% of the pixels are below gray level 40, which
  reverses the contrast that the CNN may use to find ground, pipes and enemies. The trained policies
  behave like near-constant action patterns on 1-2. *Untested hypothesis:* separating palette from layout would
  need a control level such as 1-3, or saliency checks.
  <!-- src: S4 section 5 (72% < gray 40, from the stage-4 protocol) -->
- **The Goomba pair at x ≈ 180,** right after the drop-in start. Fixed action patterns die there.
  Random play survives it in about 3 of 4 episodes, but the trained agents survive it in only about
  half (46–60% of episodes), so a learned skill becomes a liability. The deterministic policies also get stuck: 10–11 of
  their 90 episodes on 1-2 run into the 2,000-step cap, while sampled PPO hits it in none. This is
  consistent with action noise helping on unfamiliar states. It may also explain why the PPO
  evaluation mode reverses the DDQN–PPO order on 1-2 for these checkpoints.
  <!-- src: S4 section 3 -->

The ratio 1-2 / 1-1 is easy to misread. It flatters weak 1-1 policies, and raw max-x is not
comparable across levels (random play itself falls from 844.6 to 648.2). We therefore read the
ratio together with the gap and the difference to random play on 1-2.

## Limitations and threats to validity {#sec:disc-limits}
- **Statistics.** We have n = 3 seeds per arm. With 3 values, the bootstrap CIs are crude, and
  10-episode evaluation points are noisy. Only the seed-by-seed ordering is robust
  [@henderson2018; @agarwal2021].
- **Hardware and seeds.** Same-seed DDQN runs drift apart even on one GPU, and DDQN scored 157.7
  lower on a second GPU; all compared arms therefore ran on the same GPU. Stage 4 still uses the
  earlier checkpoints with the unscaled PPO reward.
  <!-- src: S2 section 4 -->
- **Determinism.** The emulator is deterministic, so all diversity comes from ε = 0.05 and the
  random starts, with one evaluation seed. Sticky actions [@machado2018] were only a robustness
  check on saved checkpoints (DDQN −132, PPO −27).
  <!-- src: S2 section 2 decision 5 -->
- **Scope.** The study uses one training level, one test level, two actions in the main comparison,
  one life per episode and one GPU per comparison. Because neither agent masters 1-1, the transfer
  test mostly measures *how* the agents fail.
- **Missing arms and heuristics.** The shaped-reward main runs and the tuning grid are not
  finished; the pilot shows only that a non-potential-based term [@ng1999] can make giving up
  optimal, and the hacking heuristics missed that collapse.

## Comparison with prior work {#sec:disc-prior}
There is no published number on our setup to compare with (@sec:bg-mario). Compared with the Atari
literature, our budget is an order of magnitude smaller [@mnih2015; @schulman2017], so partial
progress without reliable completion is expected. Our evaluation choices follow @machado2018 and
@agarwal2021: perturbed starts, a final window fixed in advance, per-seed values and references
measured under the same protocol. These choices change the conclusions. Under the plain stage-1
floor (661.7), PPO's score of 793.2 would look like learning. Under the protocol-matched floor
(844.6), it does not.
<!-- src: S1; 05-results @tbl:stage2 -->
