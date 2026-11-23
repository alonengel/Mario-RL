# Discussion {#sec:discussion}

<!-- Rewritten 2026-11-22 (Baruh's agent); updated the same day to the agreed stage-2 settings and the
node main runs. Numbers are those of @sec:results; sources as listed there (S2 = stage-2 node report/
record, S2g = GTX 1080 replication, S3 = stage-3 pilot report, S4 = stage-4 prelim report/record,
FM = figures_manifest.json). Updated 2026-11-23 with stage 3 (S3m = reports/stage-3-reward-shaping/
main-gtx1080-2026-11-22.md) and the node stage-4 results (S4 = reports/stage-4-generalization/main-node-2026-11-22.md). -->

## Interpretation {#sec:disc-interp}
Double DQN learns more of 1-1 than PPO within 1M agent steps: all three DDQN seeds are above all
three PPO seeds, in both PPO evaluation modes, at both PPO reward scales and on a second GPU. In
absolute terms the result is modest: DDQN is about 330 above random play, PPO is at the random
level, and neither completes the level in evaluation. The largest single effect we found is not the
algorithm but the action set (+357 for DDQN with 7 actions). Our shaped reward did not help: it
mostly added a dense progress signal that the default reward already gives, and its gap to the
default reward is within the run-to-run noise. The most robust finding of the transfer test is
negative: none of the tested agents transfers its 1-1 skill to 1-2, and on the new level all of
them do worse than random play.
<!-- src: S2 summary; S2 section 2 (7 actions); S3m summary; S4 summary -->

## Why PPO underperforms here {#sec:disc-ppo}
The decision tests rule out two candidate causes and leave two.

- **Not the evaluation mode (decision 8).** Re-evaluating PPO with sampled actions changes its
  score by −34.8 (CI [−262.1, +161.5]) and leaves DDQN ahead by 417.5 on 1-1.
  <!-- src: S2 section 2 decision 8; scores.csv distinct_of_30 -->
- **Not only the reward scale (decision 9).** The Atari PPO settings assume rewards clipped to ±1
  [@mnih2015; @raffin2020]; at our scale every PPO seed collapsed. Scaling by 1/15 removed the
  collapse and added about 156, but DDQN stays 383 ahead. Reward and value normalisation matter for
  PPO [@engstrom2020; @huang2022]; DDQN's Huber loss bounds its gradients instead.
  <!-- src: S2 section 3; seed_stats.json differences -->
- **Discount mismatch (decision 2).** DDQN uses $\gamma$ = 0.9 (an effective horizon of about 10
  agent steps) and PPO 0.99 (about 100) (@sec:objective). Surviving the next Goomba is a
  short-horizon problem. The test with DDQN at 0.99 supports this direction: it lost 422 points
  with every seed. We did not test PPO with a shorter horizon, so this remains a confound by design.
  <!-- src: S2 section 2 decision 2 -->
- **Budget and data reuse.** 1M agent steps are 4M frames, against 40M for PPO [@schulman2017] and
  50M for DQN [@mnih2015] on Atari. DDQN replayed each transition about 10 times (330,000 updates
  of 32); PPO used each for 4 epochs. At a small budget this reuse may count for more than PPO's
  parallelism, although with DDQN's wall time PPO could have used about 4× more steps.
  <!-- src: stage2_ddqn_s*/summary.json totals.updates = 330000; S2 / 05-results "Cost" -->

## Generalization failure modes {#sec:disc-gen}
The 1-2 results fit the overfitting picture of @zhang2018 and @cobbe2019. One training level is the
smallest case of the zero-shot setting [@kirk2023], and it gives no transfer. Two features of 1-2
explain the failure pattern we see:

- **Dark background.** In 1-2, 72% of the pixels are below gray level 40, which reverses the
  contrast of 1-1's light sky that the CNN may use. *Untested hypothesis:* a control level such as
  1-3, or saliency checks, would separate palette from layout.
  <!-- src: S4 section 5 (72% < gray 40, from the stage-4 protocol) -->
- **The Goomba pair at x ≈ 180,** right after the drop-in start. Fixed action patterns die there.
  Random play survives it in about 3 of 4 episodes, the trained agents in only 47–70%, so a learned
  skill becomes a liability. Top-action PPO is the extreme case: on 1-2 it plays one fixed action.
  The greedy DDQN policies also get stuck (10–18 of 90 episodes run into the 2,000-step cap), while
  sampled PPO never does. This is consistent with action noise helping on unfamiliar states, and
  it explains why the PPO evaluation mode reverses the DDQN–PPO order on 1-2.
  <!-- src: S4 table (x < 200: 0.30-0.53; cap: DDQN 18 / 10 / 14, PPO 0) -->

The ratio 1-2 / 1-1 flatters weak 1-1 policies (the shaped arm's 0.60), and raw max-x is not
comparable across levels, so we read it together with the difference to random play on 1-2.

## Limitations and threats to validity {#sec:disc-limits}
- **Statistics.** With n = 3 seeds per arm the bootstrap CIs are crude, and only effects larger than
  about 240–320 (stage 3) or a seed-by-seed ordering are robust [@henderson2018; @agarwal2021].
- **Hardware and seeds.** Before the MIOpen fix, same-seed DDQN reruns on the RX 7900 XTX were
  independent samples (@sec:repro); DDQN scored 157.7 lower on the GTX 1080, within that spread.
  All compared arms therefore ran on the same GPU. The stage-3 default arm reuses the stage-2 runs,
  which ran on another day and commit; we have not checked that the newer commit reproduces them.
  <!-- src: S2 section 4; S3m Reproducibility -->
- **Determinism.** All evaluation diversity comes from ε = 0.05 and the random starts, with one
  evaluation seed; sticky actions [@machado2018] were only a robustness check.
  <!-- src: S2 section 2 decision 5 -->
- **Scope.** One training and one test level, two actions, one life per episode. Because no agent
  masters 1-1, the transfer test mostly measures *how* the agents fail.
- **Missing arms and heuristics.** The tuning grid has not been run; stage 3 used one algorithm
  and one shaping configuration. A non-potential-based term [@ng1999] can make giving up optimal
  (pilot), and the hacking heuristics, not re-tuned since, missed that collapse.

## Comparison with prior work {#sec:disc-prior}
There is no published number on our setup (@sec:bg-mario). Our budget is an order of magnitude
below the Atari literature [@mnih2015; @schulman2017], so partial progress without reliable
completion is expected. Our evaluation follows @machado2018 and @agarwal2021, and this changes the
conclusions: under the plain stage-1 floor (661.7) PPO's 793.2 would look like learning, under the
protocol-matched floor (844.6) it does not.
<!-- src: S1; 05-results @tbl:stage2 -->
