# Discussion {#sec:discussion}

<!-- Rewritten 2026-11-22 (Baruh's agent). Numbers are those of @sec:results; sources as listed there
(S2 = stage-2 prelim report/record, S3 = stage-3 pilot report, S4 = stage-4 prelim report/record,
FM = figures_manifest.json). Everything here is conditional on the unapproved stage-2 settings. -->

## Interpretation {#sec:disc-interp}
Under the proposed settings, Double DQN learns more of 1-1 than PPO within 1M agent steps. All
three DDQN seeds are above all three PPO seeds, and DDQN is ahead in both PPO evaluation modes.
The result is modest in absolute terms. DDQN is only about 150–175 above random play under the
same protocol, and neither algorithm completes the level. The more robust finding is negative:
none of these agents transfers its 1-1 skill to 1-2, and on the new level all of them do worse than
random play.

## Why PPO underperforms here {#sec:disc-ppo}
We see four candidate causes. Our design does not separate them, so none of them is established.

- **Evaluation mode (decision 8).** PPO is trained with sampled actions but evaluated with the
  argmax action. Its training episodes go further than its deterministic evaluation, and sampling
  helps two seeds and hurts the third (@sec:res-stage2). So the argmax of a stochastic policy is
  not reliably a good deterministic policy. DDQN, in contrast, is trained for the greedy policy it
  is evaluated with.
  <!-- src: S2 sections 2-3 -->
- **Discount mismatch (decision 2).** DDQN uses $\gamma$ = 0.9 (an effective horizon of about 10 agent steps) and
  PPO uses 0.99 (about 100) (@sec:objective). Surviving the next Goomba is a short-horizon problem, so
  the shorter horizon may suit DDQN's targets, and PPO's longer horizon makes its advantage estimates
  noisier. This is a confound by design and was not ablated.
- **Reward scale (decision 9).** The Atari PPO settings assume rewards clipped to ±1
  [@mnih2015; @raffin2020], but our returns are in the hundreds to thousands. The value losses in
  the thousands and the policy steps far beyond the clip range (@sec:res-stage2) are the expected
  symptoms; every seed was almost deterministic for 13–74 updates before it recovered, and a 1/15
  reward scale avoided this in a 100k pilot. Reward and value normalisation are known to matter for PPO
  [@engstrom2020; @huang2022]. DDQN sees the same unscaled reward, but its Huber loss bounds the
  gradients.
  <!-- src: FM fig_ppo_stability; S3 collapse table; 04-methodology (1/15 pilot) -->
- **Budget and data reuse.** 1M agent steps are 4M frames, against 40M for PPO
  [@schulman2017] and 50M for DQN [@mnih2015] on Atari. DDQN made 330,000 updates of 32 samples,
  so each transition was replayed about 10 times. PPO used each transition for 4 epochs and then
  discarded it. At a small budget, the off-policy reuse may count for more than PPO's parallelism. PPO
  is the better choice per wall-clock hour (about 7× faster here), and with the same wall time it
  could have used several times more steps.
  <!-- src: S4 summary.json checkpoints[].meta.n_updates = 330000; S2 section 5 -->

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
  consistent with action noise helping on unfamiliar states. It may also explain why decision 8
  reverses the DDQN–PPO order on 1-2.
  <!-- src: S4 section 3 -->

The ratio 1-2 / 1-1 is easy to misread. It flatters weak 1-1 policies, and raw max-x is not
comparable across levels (random play itself falls from 844.6 to 648.2). We therefore read the
ratio together with the gap and the difference to random play on 1-2.

## Limitations and threats to validity {#sec:disc-limits}
- **Unapproved settings.** Decisions 1, 2, 8 and 9 shape the result. Any of them could change the
  1-1 ranking margin, and decision 8 already flips the 1-2 order.
- **Statistics.** We have n = 3 seeds per arm. With 3 values, the bootstrap CIs are crude, and 10-episode evaluation points are
  noisy. DDQN s0's final window contains its best point (1605.6 at 950k). Only the
  seed-by-seed ordering is robust [@henderson2018; @agarwal2021].
  <!-- src: FM fig_eval_curves ddqn_s0 best_point_max_x_mean -->
- **Determinism.** The emulator is deterministic, so all diversity comes from ε = 0.05 and the
  random starts, with one evaluation seed. Sticky actions [@machado2018] were not used.
- **Scope.** The study uses one training level, one test level, two actions, one life per episode
  and one GPU. Because neither agent masters 1-1, the transfer test mostly measures *how* the agents
  fail.
- **Missing arms and heuristics.** The shaped-reward main runs and the tuning grid were not run;
  the pilot shows only that a non-potential-based term [@ng1999] can make giving up optimal, and
  the hacking heuristics missed that collapse.

## Comparison with prior work {#sec:disc-prior}
There is no published number on our setup to compare with (@sec:bg-mario). Compared with the Atari
literature, our budget is an order of magnitude smaller [@mnih2015; @schulman2017], so partial
progress without reliable completion is expected. Our evaluation choices follow @machado2018 and
@agarwal2021: perturbed starts, a final window fixed in advance, per-seed values and references
measured under the same protocol. These choices change the conclusions. Under the plain stage-1
floor (661.7), deterministic PPO would look like it had learned something. Under the
protocol-matched floor (844.6), it does not.
