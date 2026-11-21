# 5. Results

> **Draft status (2026-11-21, Baruh's agent).** Stage 1 is complete. Stage 2 has pilots, **all
> three 1M-step PPO seeds and one 1M-step Double DQN seed (seed 0)**, all on the GTX 1080; DDQN
> seeds 1–2 were started on 2026-11-21 and are not used. Any DDQN-vs-PPO statement is therefore
> **preliminary (1 DDQN seed)** and is labelled that way everywhere. None of the stage-2 main runs
> has a committed experiment record yet (raw run folders only). Everything not measured yet is a
> visible `[[TBD: ...]]` block, with the table already shaped so the numbers only need to be filled
> in. Every number below comes from a
> committed experiment record or a run file that was read for this draft; the source of each is in
> the table at the end of this section ("Where the numbers come from").
> Figures: `public/reports/final/figures/`, made by `public/project/scripts/make_figures.py` (the
> manifest `figures_manifest.json` lists the inputs and the numbers each figure shows).

All agents are trained and evaluated on `SuperMarioBros-1-1-v0` (gym-super-mario-bros 9.1.0,
default reward, one life per episode, actions {right, right+A}, frame skip 4) unless stated
otherwise. "max x" is the furthest horizontal position Mario reaches in an episode; it is the main
success measure next to the completion rate, because the return depends on the reward variant
(Section 3.4). "Agent steps" count environment steps after frame skip (1 agent step = 4 frames).

## 5.1 The non-learning floor

**Table 5.1 — Non-learning policies on 1-1 (stage 1; 30 episodes per policy and seed; cap 2,000
agent steps).** Source: record `2026-11-19_baselines-1-1`.

| Policy | Episodes | Completion | max x: mean ± std / median / max | Mean return ± std | Distinct episodes |
|---|---|---|---|---|---|
| Random, seed 0 | 30 | 0.00 | 633.2 ± 326.8 / 692.5 / 1414 | 545.6 ± 301.0 | 22/30 |
| Random, seed 1 | 30 | 0.00 | 793.9 ± 347.6 / 722.5 / 1418 | 695.4 ± 318.8 | 29/30 |
| Random, seed 2 | 30 | 0.00 | 558.2 ± 308.5 / 296 / 1140 | 477.3 ± 283.3 | 18/30 |
| **Random, pooled** | **90** | **0.00** | **661.7 ± 342.5 / 695 / 1418** | **572.8 ± 314.8** | |
| Always-Right | 30 | 0.00 | 296 (every episode) | 231.0 | 1/30 |
| Always-Right+Jump | 30 | 0.00 | 296 (every episode) | 231.0 | 1/30 |

![Figure 5.1](../figures/fig_baselines.png)

*Figure 5.1 — Non-learning floor on 1-1. Dots: episodes; bar and number: mean; dotted line:
median. The fixed policies replay one identical episode and die at the first Goomba (x = 296).*

- No non-learning policy finishes the level. The two fixed policies are **one sample each, not 30**:
  the emulator and the reset are deterministic, so a deterministic policy replays the same episode
  (std 0, 1 distinct episode out of 30). Holding A gives a single jump (A must be released to jump
  again), so Always-Right+Jump plays exactly like Always-Right after landing and dies at the same
  Goomba at agent step 40.
- Random play passes the first Goomba (max x > 296) in 62 % of episodes and passes x = 1000 in
  17 %. The spread between random seeds is large (seed means 558.2 to 793.9; sample std of the three
  seed means 120.4), which is why every learned configuration is run with ≥ 3 seeds and compared
  with the pooled 90 episodes.
- Under the stage-2 **evaluation protocol** (ε = 0.05 and a random 0–30-step start, Section 3.3)
  the same two references score differently on 1-1: random mean max x **828.7**, always-right
  **336.8** (10 episodes each, eval seed 1000; stage-4 evaluator check). Learned agents are compared
  with the reference measured under the *same* protocol: Table 5.1 for training-time episodes, these
  two numbers for evaluation episodes.

## 5.2 Stage-1 Double DQN pilot (100k agent steps, 1 seed)

Tutorial hyperparameters (Section 3.1) except the exploration schedule: ε decays multiplicatively
from 1.0 to the floor 0.1 at step 80,000 (the tutorial's rate would still be at 0.975 after 100k
steps). Source: record `2026-11-19_ddqn-pilot-100k`.

**Table 5.2 — DDQN pilot vs the floor (training episodes, ε-greedy).**

| Window | Episodes | Completion | max x: mean ± std / median | Share max x > 1000 | Mean return |
|---|---|---|---|---|---|
| Random, pooled (Table 5.1) | 90 | 0 | 661.7 ± 342.5 / 695 | 17 % | 572.8 |
| Burn-in (≤ 10k steps, no updates) | 37 | 0 | 734.7 ± 318.2 / 710 | 16 % | 632.8 |
| Steps 80–100k (ε = 0.1) | 141 | 0 | 807.8 ± 389.6 / 706 | 38 % | 725.7 |
| **Last 100 episodes** | **100** | **0** | **832.5 ± 383.9 / 714** | **39 %** | **749.6** |

![Figure 5.2](../figures/fig_ddqn_pilot.png)

*Figure 5.2 — Stage-1 DDQN pilot (100k agent steps, seed 0, GTX 1080). Top: max x per training
episode and its 20-episode moving mean; bottom: ε.*

- The last 100 episodes are above the pooled random floor by +171 in mean max x (bootstrap 95 % CI
  +66 to +276; Mann-Whitney p = 0.006), and the share of episodes past x = 1000 doubles (17 % →
  39 %), but they are **not** clearly above the run's own burn-in (+98, CI −29 to +226, p = 0.31).
  With one seed this is a working pipeline with at most a weak learning signal.
- No episode reaches the flag (0 of 652). The best episode (max x 2,471) happened at ε ≈ 0.70,
  i.e. mostly by chance.
- Mean Q grew from 2.7 (0–20k) to 25.8 (80–100k) and the loss from 0.62 to 1.12: the
  bootstrapped values were still rising at the end of the pilot.

## 5.3 Stage-2 pilots: throughput and the evaluation check

**Table 5.3 — Throughput on the GTX 1080 PC (CUDA 12.6, torch 2.14.0, Windows 10).** Training
steps/s exclude evaluation time.

| Run | Algorithm, setting | Agent steps | Training steps/s | Overall steps/s | Notes |
|---|---|---|---|---|---|
| `ddqn_basic_1-1_s0_pilot100k` (stage 1) | DDQN, 1 env | 100,000 | ≈ 78 (learning phase) | 80.8 | ≈ 130 steps/s during burn-in (no updates) |
| `ddqn_check30k` (stage 2) | DDQN, 1 env, periodic eval | 30,000 | 88.8 | 87.0 | code check (short ε schedule, 3 eval episodes), not a result |
| `ppo_nenvs_probe/n4` | PPO, 4 envs | 10,240 | 464.9 | 411.7 | 10k-step probe |
| `ppo_nenvs_probe/n8` | PPO, 8 envs | 10,240 | 659.2 | 526.2 | 10k-step probe |
| `ppo_nenvs_probe/n12` | PPO, 12 envs | 10,752 | 805.3 | 611.1 | 10k-step probe |
| `ppo_basic_1-1_s0_pilot100k` | PPO, 8 envs | 100,352 | **734.9** | 606.8 | 165 s wall |
| `ppo_rscale15_1-1_s0_pilot100k` | PPO, 8 envs, reward × 1/15 | 100,352 | 746.8 | 626.2 | |
| `ppo_default_1-1_s0` (1M, main) | PPO, 8 envs | 1,000,448 | 535.1 | 440.5 | shared the CPU with six stage-3 pilots for its first ≈ 26 min (see text) |
| `ppo_default_1-1_s1` (1M, main) | PPO, 8 envs | 1,000,448 | 647.9 | 539.5 | 1,854.3 s wall, 306.4 s of it evaluation |
| `ppo_default_1-1_s2` (1M, main) | PPO, 8 envs | 1,000,448 | 788.2 | 657.0 | 1,522.7 s wall, 249.7 s of it evaluation |
| `ddqn_default_1-1_s0` (1M, main) | DDQN, 1 env | 1,000,000 | 80.2 | 78.2 | 12,783.1 s wall (3 h 33 min), 315.0 s of it evaluation; 330,000 updates |

- **PPO with 8 parallel environments trains about 8–10× faster in wall time than the single-env
  DDQN** on the same PC. In the 1M main runs without overlapping jobs: 647.9 and 788.2 (PPO seeds 1
  and 2) vs 80.2 (DDQN seed 0) training steps/s, ratios 8.1 and 9.8; per 1M agent steps including
  evaluation, 25–31 min for PPO vs 3 h 33 min for DDQN (ratio 6.9 and 8.4). The two stage-2 pilots
  gave the same picture (734.9 vs 88.8, ratio 8.3). The gap comes from stepping 8 emulators in
  parallel and from PPO doing one gradient phase per 1,024 steps instead of one minibatch update
  every 3 steps; it is a property of the two algorithms as configured, not of their sample
  efficiency (the comparison in 5.4 is per agent step).
- PPO seed 0 was slower (535.1 training steps/s) because six stage-3 PPO pilots ran on the same PC
  from 11:21 to 11:48 UTC while it ran from 11:22:55 to 12:00:37 UTC (start and end times from the
  `summary.json` files). Its throughput is therefore not a clean benchmark. The PPO seeds 1 and 2
  (12:00:43–12:56:59 UTC) and DDQN seed 0 (12:57:54–16:30:57 UTC) do not overlap any other run
  folder; other processes on the PC were not logged, so the seed-1/seed-2 difference (647.9 vs
  788.2) is unexplained.
- **Evaluation check (100k PPO pilot).** Evaluation with ε = 0.05 and the deterministic policy gave
  mean max x 625.2 at 50k and 545.7 at 100k (10 episodes each; no completion). Re-loading the final
  checkpoint with the stage-4 evaluator reproduced **545.7 exactly**, which confirms that the
  loader and the evaluator are deterministic and match the training-time evaluation.
- **PPO policy collapse at the unscaled reward (pilot).** At 7,168 steps the approximate KL between
  successive policies reached 0.52 with a clip fraction of 0.75, and the policy entropy then fell to
  0.033 nats (the maximum for 2 actions is ln 2 ≈ 0.693). The pilot with rewards scaled by 1/15 did
  not collapse (minimum entropy 0.50; median value loss 13.6 vs 1,916.5 unscaled) but its
  deterministic evaluation was not better (544.5 at both points). Discussed in Section 6.1.

## 5.4 Double DQN vs PPO (stage 2, main comparison)

### Runs and settings
Seven 1M-step runs were started on the GTX 1080; four have finished and are used here (raw folders
under `runs/stage-2-dqn-vs-ppo/main-gtx1080/`):

| Run | Seed | Agent steps | Training episodes | Commit recorded in `summary.json` | Settings |
|---|---|---|---|---|---|
| `ppo_default_1-1_s0` | 0 | 1,000,448 | 6,680 | `cd85c14` (see note) | PPO, Section 3.1: 8 envs, n_steps 128, batch 256, 4 epochs, lr 2.5e-4 → 0 linearly, clip 0.1, entropy coef. 0.01, γ 0.99, GAE λ 0.95, reward scale 1.0; 977 rollouts of 1,024 steps |
| `ppo_default_1-1_s1` | 1 | 1,000,448 | 7,250 | `cd85c14` (see note) | same |
| `ppo_default_1-1_s2` | 2 | 1,000,448 | 6,380 | `0a9ef5d` | same |
| `ddqn_default_1-1_s0` | 0 | 1,000,000 | 7,318 | `0a9ef5d` | Double DQN, Section 3.1: γ **0.9**, lr 2.5e-4, batch 32, buffer 100k, burn-in 10k, learn every 3, target sync 10k; ε **linear 1.0 → 0.05 over the first 100k steps**, then 0.05 |
| `ddqn_default_1-1_s1`, `_s2` | 1, 2 | — | — | — | running since 2026-11-21 14:32 (local); **not used** |

These are the settings proposed in stage-2 decisions 1 (ε schedule), 2 (DDQN γ 0.9), 8 (PPO
evaluated with `deterministic=True`) and 9 (PPO reward scale 1.0). [[TBD: record the team's
approval of decisions 1, 2, 8 and 9, or rerun the affected arm.]]
Note on the commit field: it is the checked-out commit when the run started. The PPO seed-0 and
seed-1 summaries already contain the stage-3 logging (`hacking`, `default_return`) that was
committed only in `0a9ef5d`, so those two runs used `cd85c14` plus the then-uncommitted stage-3
trainer changes. With `--reward default` that code is a step-for-step passthrough (stage-3 pilot
report: bit-identical to the stage-2 code on every old column), so all three PPO seeds ran the same
algorithm. [[TBD: experiment records for the four runs that state this.]]

### Training-time learning curves
![Figure 5.3](../figures/fig_learning_curves.png)

*Figure 5.3 — Stage 2, 1-1, default reward: training-episode max x (100-episode moving mean) vs
agent steps. PPO: mean of 3 seeds with min–max band. Double DQN: 1 seed, labelled preliminary.
Training episodes use the behaviour policy (PPO samples from its policy, DDQN is ε-greedy with
ε = 0.05 after 100k steps).*

**Table 5.4 — Training episodes per 100k agent steps** (PPO: mean over the 3 seeds, with the range
of the 3 seed means for max x; DDQN: seed 0 only; computed from `metrics.csv`).

| Agent steps | PPO episodes | PPO max x mean [seed range] | PPO max x median | PPO share > 1000 | PPO share of right+A | DDQN episodes | DDQN max x mean | DDQN max x median | DDQN share > 1000 | DDQN share of right+A | DDQN mean Q |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0–100k | 614 | 477.3 [449.4–499.1] | 296 | 4 % | 0.39 | 592 | 716.0 | 702 | 24 % | 0.53 | 14.4 |
| 100–200k | 705 | 602.0 [532.3–664.9] | 553 | 14 % | 0.53 | 957 | 566.2 | 296 | 16 % | 0.66 | 34.3 |
| 200–300k | 780 | 625.2 [526.2–714.3] | 556 | 19 % | 0.70 | 857 | 657.7 | 689 | 26 % | 0.69 | 43.1 |
| 300–400k | 711 | 747.5 [723.3–776.6] | 702 | 29 % | 0.87 | 724 | 740.3 | 697 | 30 % | 0.67 | 42.9 |
| 400–500k | 659 | 770.8 [684.6–816.0] | 712 | 30 % | 0.75 | 653 | 883.9 | 898 | 46 % | 0.62 | 44.7 |
| 500–600k | 685 | 804.8 [768.1–836.8] | 742 | 34 % | 0.73 | 862 | 695.4 | 702 | 25 % | 0.59 | 48.9 |
| 600–700k | 683 | 821.9 [812.5–831.5] | 747 | 36 % | 0.73 | 837 | 735.5 | 702 | 30 % | 0.55 | 50.0 |
| 700–800k | 641 | 868.0 [837.9–908.8] | 826 | 41 % | 0.76 | 672 | 892.4 | 898 | 46 % | 0.55 | 51.5 |
| 800–900k | 643 | 871.2 [847.4–896.5] | 832 | 41 % | 0.76 | 591 | 942.2 | 1126 | 52 % | 0.53 | 50.0 |
| 900k–1M | 650 | 862.7 [844.8–891.7] | 822 | 41 % | 0.75 | 573 | 996.1 | 900 | 50 % | 0.52 | 49.2 |

(PPO episodes and medians are seed means, rounded. The DDQN 0–100k row includes the 10k-step
burn-in, which is uniform random play at ε ≈ 1. The last row includes the few episodes that
ended after step 1,000,000.)

- **Both algorithms end above the stage-1 random floor in training** (661.7). Last 100 training
  episodes: PPO 892.1 / 925.9 / 824.8 (seeds 0/1/2; mean 880.9 ± 51.5, sample std), DDQN seed 0
  949.3 (std 373.0, median 704, 43 % past x = 1000).
- **The shapes differ.** PPO rises steadily after a slow start (median 296 in the first 100k:
  most episodes die at the first Goomba) and flattens at ≈ 860–870 from 700k on, with a narrow
  seed band. The single DDQN curve starts at the level of random play (the ε ≈ 1 phase), falls
  when ε reaches 0.05 at 100k (566.2 in 100–200k, median 296), and then oscillates between ≈ 700
  and ≈ 1000 with no clear plateau. Its mean Q rises from 14.4 to ≈ 50 by 600k and stays there.
- **Flags in training:** PPO 1 of 20,310 episodes (seed 0, step 688,856, max x 3,161); DDQN 2 of
  7,318 (steps 810,156 and 868,306, max x 3,161).
- **Jumping.** The share of right+A differs between PPO seeds: seed 1 holds right+A in 0.96 of
  steps from the first 100k on (475 `jump_spam` episode flags), seeds 0 and 2 start near 0.10 and
  reach 0.84–0.90 at 300–400k; from 600k on the three seeds sit between 0.65 and 0.84. DDQN stays near 0.52–0.69 throughout.

### Evaluation
![Figure 5.4](../figures/fig_eval_curves.png)

*Figure 5.4 — Evaluation mean max x every 50k agent steps (10 episodes per point, ε = 0.05, mixed
random start 0–30 steps, eval seed 1000; PPO `deterministic=True`, DDQN greedy; DDQN also once
after burn-in at 10k). PPO: mean of 3 seeds with min–max band; DDQN: 1 seed. Shaded: the final
window (last 3 points). Reference lines under the same protocol.*

**Table 5.5 — Final evaluation on 1-1 per seed** (final window = last 3 evaluation points = 30
episodes per seed; for PPO 900,096 / 950,272 / 1,000,448 steps, for DDQN 900k / 950k / 1M; std =
population std over the 30 episodes, as in the run summaries; "±" in the mean rows = sample std over
the seed values).

| Algorithm | Seed | Completion | max x mean (std) | max x median | max x max | Share > 296 / > 1000 / > 2000 | Default return | Mean length | Distinct episodes | Steps to eval mean max x ≥ 1000 | Steps to first flag (eval / train) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Double DQN | 0 | **1/30 (0.03)** | **1,147.6** (593.9) | 1,127.5 | 3,161 | 97 % / 63 % / 7 % | 1,059.1 | 188.5 | 29/30 | 250,000 (see text) | 950,000 / 810,156 |
| Double DQN | 1 | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| Double DQN | 2 | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| **Double DQN, mean ± std** | | [[TBD]] | [[TBD]] | | | [[TBD]] | [[TBD]] | | | | |
| PPO | 0 | 0/30 | 545.7 (343.4) | 297.0 | 1,414 | 67 % / 10 % / 0 % | 463.5 | 132.2 | 15/30 | > 1,000,448 (not reached) | > 1,000,448 / 688,856 |
| PPO | 1 | 0/30 | 624.0 (354.0) | 679.0 | 1,407 | 73 % / 13 % / 0 % | 540.1 | 141.9 | 15/30 | > 1,000,448 | > 1,000,448 / > 1,000,448 |
| PPO | 2 | 0/30 | 755.3 (361.0) | 827.5 | 1,413 | 87 % / 33 % / 0 % | 670.2 | 153.3 | 24/30 | > 1,000,448 | > 1,000,448 / > 1,000,448 |
| **PPO, mean ± std (3 seeds)** | | **0.00** | **641.7 ± 105.9** | | | – / 19 ± 13 % / 0 % | **557.9 ± 104.5** | | | not reached by any seed | |
| Random (eval protocol) | — | 0/10 | 828.7 | [[TBD: re-measure with 30 episodes]] | | | | | | | |
| Always-Right (eval protocol) | — | 0/10 | 336.8 | | | | | | | | |

- **PPO (3 seeds) stays below the random reference under the evaluation protocol.** Final
  max x 545.7 / 624.0 / 755.3, mean 641.7 ± 105.9, against 828.7 for random play under the same
  protocol (10 episodes). Only 1, 1 and 3 of each seed's 20 evaluation points are above 828.7. No
  PPO evaluation episode completed the level (0 of 600), and no seed's evaluation mean reached
  max x 1,000 at any point (best points: 947.1 at 650,240, 839.8 at 850,944, 919.0 at 800,768).
- **The one DDQN seed is above the random reference and completed the level once in evaluation.**
  Final max x 1,147.6 (median 1,127.5; 63 % of the 30 episodes past x = 1000), and 8 of its 21
  evaluation points are above 828.7. The flag was reached in 1 of the 210 DDQN evaluation episodes,
  at the 950k point. Its evaluation curve is noisy: the first point ≥ 1,000 is at 250,000 steps
  (1,009.1), but the next point drops to 680.0, and only 4 of 21 points reach 1,000 (250k, 650k,
  950k, 1M). The final window contains the run's best point (1,605.6 at 950k); without it, the mean
  of the 900k and 1M points is 918.7.
- **Preliminary difference (1 DDQN seed).** DDQN seed 0 minus the 90 pooled PPO final-window
  episodes: +506.0 in mean max x; bootstrap 95 % CI over episodes +288.8 to +739.9; resampling the
  PPO seeds first and then their episodes, +264.9 to +759.3 (20,000 resamples, numpy, seed 0);
  Mann–Whitney U = 2,096.5, normal approximation z = 4.54, p < 0.001. These intervals do **not**
  include DDQN's seed-to-seed variation, which is unknown with one seed, so they are no evidence for
  an algorithm-level difference yet.
- **The PPO evaluation saturates on a few trajectories.** Seeds 0 and 1 have 15 distinct episodes
  out of 30 in their final windows (seed 2: 24); several points of different seeds have identical
  aggregates (e.g. mean max x 544.5 and mean length 125.0 at 250,880 and 300,032 for seed 0 and at
  50,176 for seed 1). DDQN's final window has 29 distinct episodes. This is the deterministic-emulator
  effect of Section 5.1: with a deterministic policy only the ε-actions and the random start create
  diversity.
- **Training and evaluation disagree for PPO, not for DDQN.** PPO's last-100 training mean
  (880.9 over seeds, sampled actions) is 239 above its final evaluation mean (641.7, deterministic
  actions); DDQN's training (949.3, ε = 0.05) and evaluation (1,147.6, greedy + ε 0.05) numbers are
  on the same side of the floor. Section 6.1 discusses why.

![Figure 5.5](../figures/fig_ppo_stability.png)

*Figure 5.5 — PPO at the unscaled default reward, 3 seeds: policy entropy and approximate KL per
update (x axis linear to 50k, logarithmic after).*

**Table 5.6 — PPO stability per seed** (from `progress.csv`, one row per update of 1,024 steps;
clip range 0.1; maximum entropy for 2 actions ln 2 ≈ 0.693).

| Seed | approx. KL max (step) | Clip fraction at that update | Entropy min (step) | Updates with entropy < 0.1 | Final entropy | Median value loss |
|---|---|---|---|---|---|---|
| 0 | 1.094 (4,096) | 0.938 | 2.2 × 10⁻⁷ (22,528) | 40 | 0.527 | 2,495 |
| 1 | 0.661 (158,720) | 0.669 | 3.3 × 10⁻⁴ (90,112) | 74 | 0.463 | 2,797 |
| 2 | 3.882 (4,096) | 0.938 | 3.7 × 10⁻³ (5,120) | 13 | 0.566 | 2,748 |

- **Every seed went near-deterministic early and recovered.** Seeds 0 and 2 made one very large
  policy step at 4,096 steps (approx. KL 1.09 and 3.88, 11× and 39× the clip range) and their
  entropy fell to ≈ 0; seed 1's largest step came later (158,720) and it spent the most updates
  below entropy 0.1 (74). All three end with entropy 0.46–0.57. The median value loss of
  2,495–2,797 shows the critic fitting returns in the hundreds to thousands (Section 6.1).
- **Reward-hacking heuristics** (Section 3.4, `mario_common.hacking`): no run-level flag in any of
  the four runs. Episode flags over all training episodes:

  | Run | Episodes | stall | death after stall | clock-out | jump spam | score farming |
  |---|---|---|---|---|---|---|
  | PPO s0 | 6,680 | 85 | 48 | 33 | 129 | 0 |
  | PPO s1 | 7,250 | 47 | 12 | 0 | 475 | 0 |
  | PPO s2 | 6,380 | 101 | 52 | 31 | 3 | 0 |
  | DDQN s0 | 7,318 | 36 | 16 | 6 | 1 | 0 |

  In the last 100 training episodes no flag occurs in any PPO seed; DDQN has 2 % stall and 1 %
  clock-out episodes there.

### Main comparison: what is still missing
> **[[TBD: stage-2 main runs]]** DDQN seeds 1–2 (running on the GTX 1080 since 2026-11-21). When
> they finish: fill the DDQN rows of Table 5.5 from `analyze_runs.py` over the six run folders
> (final window = last 3 evaluation points), regenerate Figures 5.3–5.5 with `make_figures.py` (with
> 3 DDQN seeds the "preliminary" label disappears automatically), and replace the preliminary
> bootstrap above with the seed-level comparison (3 vs 3 seed means, plus the episode-level
> bootstrap as a secondary number).
> One paragraph: which algorithm learns 1-1 better per agent step and per wall-clock hour; seed
> spread; whether either beats the random reference under the evaluation protocol. If the PPO
> evaluation mode is changed to sampled actions (decision 8), report both rows.

## 5.5 Reward shaping (stage 3)

> **[[TBD: stage-3 main runs]]** Default vs shaped reward with the algorithm chosen from 5.4, 3 seeds
> each at the stage-2 budget. Source: `public/reports/stage-3-reward-shaping/` (only the 100k pilot
> report exists so far).
> Fill Table 5.7, Figure 5.6 (`fig_shaping`, regenerated from the main runs) and the
> reward-hacking table (Section 3.4 flags + one qualitative note per variant from videos).

**Table 5.7 (pre-shaped) — Reward variants, final evaluation on 1-1** (compared on completion, max x
and the *default* return, never on the shaped return).

| Variant | Seeds | Completion rate | max x mean ± std | Share > 1000 | Default return mean ± std | Steps to eval max x ≥ 1000 | Hacking flags (run / episode share) | Stall share | Jump share |
|---|---|---|---|---|---|---|---|---|---|
| default | 3 | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| shaped | 3 | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| ablation: shaped without stall term (1 seed, exploratory) | 1 | [[TBD: optional]] | | | | | | | |
| ablation: shaped with death −25 (1 seed, exploratory) | 1 | [[TBD: optional]] | | | | | | | |

**Pilot only (100k agent steps, PPO at reward scale 1.0, 3 seeds per variant; experiment record
`2026-11-20_ppo-shaping-pilot-100k`, report `stage-3-reward-shaping/pilot-2026-11-20.md`).** Figure
`fig_shaping.png` is drawn from this record and is labelled "pilot". Final evaluation (both points,
50k and 100k, 20 episodes per seed), mean max x per seed: default 585.5 / 441.4 / 544.2 (mean
523.7 ± 74.2), shaped 498.6 / 549.3 / 336.8 (mean 461.6 ± 111.0); no evaluation completion in any
run. The pilot cannot rank the rewards. Its one qualitative finding is shaped seed 2: from step 30k
on, all 1,758 training episodes are the same episode (right without jumping, death at x = 296 after
40 agent steps), with entropy 0.000. The pilot report's explanation (a hypothesis from one seed):
with the uncapped stall term (−0.1 per frame) a clock-out stall at the first pipe costs about −700,
so the shaped return ranks dying at the first Goomba (+154) above passing it and getting stuck
(≈ −200); under the default reward the order is the other way round (231 vs ≈ 270). The hacking
flags did not catch this collapse (its episodes are shorter than the flags' 100-step minimum).
[[TBD: the stage-3 main runs replace this paragraph; keep shaped s2 only as the qualitative example
in 6.1 / the talk.]]

## 5.6 Hyperparameter tuning

> **[[TBD: stage-3 tuning]]** Learning rate and batch size of the chosen algorithm, a small grid at
> the pilot budget on separate seeds (e.g. 10–12), selection metric = mean final max x on 1-1. Fill
> Table 5.8 and the sensitivity figure (F6 in the outline; not yet in `make_figures.py`). Never tuned
> on 1-2.

**Table 5.8 (pre-shaped) — Tuning grid** (final evaluation max x on 1-1, mean ± std over the
tuning seeds).

| Learning rate \ batch size | [[TBD: b₁]] | [[TBD: b₂]] | [[TBD: b₃]] |
|---|---|---|---|
| [[TBD: lr₁]] | [[TBD]] | [[TBD]] | [[TBD]] |
| [[TBD: lr₂]] | [[TBD]] | [[TBD]] | [[TBD]] |
| [[TBD: lr₃]] | [[TBD]] | [[TBD]] | [[TBD]] |

Already measured and relevant to tuning: PPO reward scale 1.0 vs 1/15 (5.3; one 100k pilot each)
and PPO with 4 / 8 / 12 environments (throughput only, Table 5.3).

## 5.7 Generalization 1-1 → 1-2 (stage 4)

> **[[TBD: stage-4 run on the stage-2/3 final checkpoints]]** Zero-shot evaluation of every main
> configuration's *final* checkpoint on 1-1 and 1-2 (same protocol, eval seed 1000; PPO both
> deterministic and sampled). Fill Table 5.9 and Figure 5.7 (`fig_generalization`, currently
> pending in the manifest because only pilot checkpoints have been evaluated).

**Table 5.9 (pre-shaped) — Zero-shot transfer** (per seed, then mean ± std; gap = max x(1-1) −
max x(1-2); ratio = max x(1-2) / max x(1-1); above random = max x(1-2) − random on 1-2).

| Configuration | Policy mode | Seed | Completion 1-1 / 1-2 | max x 1-1 | max x 1-2 | Gap | Ratio | Above random (1-2) |
|---|---|---|---|---|---|---|---|---|
| Double DQN, default reward | greedy | 0–2 | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| PPO, default reward | deterministic | 0–2 | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| PPO, default reward | sampled | 0–2 | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| [[TBD: stage-3 shaped config]] | | 0–2 | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| Random (reference) | — | — | 0.00 / 0.00 | 828.7 | 652.1 | 176.6 | 0.79 | 0 |
| Always-Right (reference) | — | — | 0.00 / 0.00 | 336.8 | 218.6 | 118.2 | 0.65 | |

What is already known about the test level (stage-4 protocol and evaluator check; pilot checkpoints
only, so **not** a generalization result): even random play loses ≈ 20 % of its max x on 1-2
(828.7 → 652.1 under the evaluation protocol), and 1-2's first pair of Goombas is at x ≈ 180, where
Always-Right dies after 24 agent steps. A 1-2 median max x near 178.5 therefore means "died at the
first enemies". Every gap is read next to the random reference gap (176.6).

## 5.8 Qualitative behaviour

> **[[TBD: videos]]** Frame strips of typical deaths on 1-1 (first Goomba at x ≈ 296, the first
> pipes, the first pit) and on 1-2 for the main configurations (F7/F8 in the outline; recorder not
> implemented yet). What is known from the logs: late in training the PPO policies press right+A in
> 65–84 % of steps and the DDQN policy in ≈ 52 % (Table 5.4); in the final evaluation window the
> shares are 0.64 / 0.79 / 0.72 (PPO seeds 0/1/2) and 0.45 (DDQN). The PPO seed-0 completed training
> episode took 611 agent steps.

## Where the numbers come from

| Numbers | File(s) |
|---|---|
| Table 5.1, Figure 5.1 | `public/experiments/stage-1-baseline/2026-11-19_baselines-1-1/` (README, `s*/metrics.csv`, `s*/summary.json`) |
| Table 5.2, Figure 5.2, DDQN throughput | `public/experiments/stage-1-baseline/2026-11-19_ddqn-pilot-100k/` (README, `metrics.csv`, `summary.json`); `public/reports/stage-1-baseline/baselines-and-pilot.md` |
| Eval-protocol references (828.7, 336.8, 652.1, 218.6), 545.7 reproduction | `public/reports/stage-4-generalization/evaluator-check-2026-11-20.md`; `runs/stage-4-generalization/pilot-checkpoints/summary.json` |
| Table 5.3 | `summary.json` of `runs/stage-2-dqn-vs-ppo/{ddqn_check30k, ppo_nenvs_probe/n4,n8,n12, ppo_basic_1-1_s0_pilot100k, ppo_rscale15_1-1_s0_pilot100k}` and `runs/stage-2-dqn-vs-ppo/main-gtx1080/{ppo_default_1-1_s0,s1,s2, ddqn_default_1-1_s0}`; stage-3 pilot times from `runs/stage-3-reward-shaping/*/summary.json` |
| PPO pilot collapse, reward-scale pilot | `progress.csv` of the two stage-2 PPO pilots; `public/stages/stage-2-dqn-vs-ppo/README.md` |
| Run table of 5.4, Tables 5.4–5.6, Figures 5.3–5.5, hacking counts, preliminary bootstrap | `runs/stage-2-dqn-vs-ppo/main-gtx1080/{ppo_default_1-1_s0, ppo_default_1-1_s1, ppo_default_1-1_s2, ddqn_default_1-1_s0}/` (`summary.json`, `metrics.csv`, `eval.csv`; `progress.csv` for PPO); `main-gtx1080/progress.txt` for which runs are still running. Window statistics and the bootstrap were recomputed from the CSVs (final-window aggregates match each PPO `summary.json["final_eval"]`) |
| Stage-3 pilot numbers, `fig_shaping` | record `public/experiments/stage-3-reward-shaping/2026-11-20_ppo-shaping-pilot-100k/` (`ppo_{default,shaped}_1-1_s{0,1,2}/`); `public/reports/stage-3-reward-shaping/pilot-2026-11-20.md` |
| Figure inputs and shown values | `public/reports/final/figures/figures_manifest.json` |

`runs/` = `A:\courses\reinforcement learning\project\runs` on Baruh's PC (raw run folders, outside
git). Before submission every stage-2 run used here must have a committed experiment record
(`public/experiments/stage-2-dqn-vs-ppo/`), and this table must point at those records instead.
The stage-3 pilot already has one. A preliminary stage-2 record
(`public/experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/`, same four runs) and report
(`public/reports/stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md`, announced to include PPO
deterministic vs sampled evaluation) and a stage-4 report on the same checkpoints
(`public/reports/stage-4-generalization/main-prelim-2026-11-21.md`) were being written by another
agent while this draft was updated; none of their numbers is used here. [[TBD: once committed,
re-point the stage-2 rows to that record, cross-check Tables 5.5–5.6 against it, and take the
sampled-evaluation and 1-2 numbers from those reports into 5.4 / 5.7.]] [[TBD: records for the
stage-2 PPO pilots.]]
