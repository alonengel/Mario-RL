# Stage 2 — DQN vs PPO on 1-1: preliminary main runs (GTX 1080, 2026-11-21)

> **Superseded as the main result (2026-11-22).** Decisions 1–9 are now agreed; the main result is
> [`main-node-2026-11-22.md`](main-node-2026-11-22.md) (node, PPO at reward 1/15). This report stays
> as the GTX 1080 replication: the DDQN settings are the agreed ones, PPO here is the scale-1.0
> ablation. The text below is unchanged from 2026-11-21.

> **PRELIMINARY.** GTX 1080 (Baruh's PC), not Alon's node. Settings are the **proposed** stage-2
> protocol ([`stages/stage-2-dqn-vs-ppo/README.md`](../../stages/stage-2-dqn-vs-ppo/README.md));
> decisions 1–9 are **not yet team-approved**. 3 seeds per algorithm (0, 1, 2), 1M agent steps each.
> Every conclusion below depends on decision 8 (PPO evaluation mode) and on those unapproved
> settings (in particular decision 1, DDQN epsilon schedule; decision 2, DDQN gamma 0.9 vs PPO 0.99;
> decision 9, PPO reward scale 1.0).

Author: Baruh (agent) · Runs launched from branch `baruh/stages-0-1` (merged in PR #4), report
completed on `baruh/results-stage2-4` · Run commits (`cd85c14`, `0a9ef5d`): see the experiment record.
Data: [`experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/`](../../experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/README.md)
(per-run `eval.csv` / `summary.json`, `analysis/comparison.csv`, `groups.csv`, `seed_stats.json`,
`comparison.png`). Final-checkpoint re-evaluation (30 episodes, both PPO modes, 1-1 and 1-2):
[`experiments/stage-4-generalization/2026-11-21_main-prelim/`](../../experiments/stage-4-generalization/2026-11-21_main-prelim/README.md).

## Summary
- **Under the proposed protocol, DDQN is ahead of PPO on 1-1 after 1M steps.** Last-3-eval-points
  mean max_x: DDQN 1018.2 ± 115.2 vs PPO (deterministic) 641.7 ± 105.9 (mean ± sample std over 3
  seeds); difference +376.5, seed-bootstrap 95% CI +233 to +520. Every DDQN seed (927–1148) is above
  every PPO seed (546–755).
- **Neither algorithm solves 1-1.** One completed evaluation episode in total (DDQN s0, 1 of 30
  last-3 episodes); training flags: DDQN 2 / 2 / 0, PPO 1 / 0 / 0 episodes.
- **Against random play the picture is modest.** Measured with the same stage-2 evaluator (eps 0.05,
  mixed starts, seed 1000, 30 episodes), random play reaches mean max_x 844.6 on 1-1. DDQN is
  +150 to +175 above that; deterministic PPO is **below** it (−203 on the last-3 numbers). The
  stage-1 floor (661.7, no perturbation) under-states what random play does under this evaluator.
- **Decision 8 matters for PPO.** Re-evaluating the final PPO checkpoints with seeded sampling instead
  of `deterministic=True` raises 1-1 mean max_x for 2 of 3 seeds (+353, +273) and lowers it for one
  (−219). DDQN stays ahead in both modes on the final checkpoints (+293 vs deterministic, +158 vs
  sampled), but the size of the gap depends on the mode.
- **Sample efficiency:** DDQN's eval mean max_x first reached 1000 at 250k / 650k / 750k steps; PPO
  never did within 1M. **Wall time:** PPO ≈ 7× faster per run (1,883 s vs 13,157 s mean, incl. eval).
- **The 1-1 lead does not carry over to 1-2** (stage 4, same checkpoints). Every final checkpoint is below random play on 1-2.
  DDQN beats deterministic PPO there, but loses to sampled PPO (−71.5, CI −117.9 to −24.4):
  [`../stage-4-generalization/main-prelim-2026-11-21.md`](../stage-4-generalization/main-prelim-2026-11-21.md).

## Setup (proposed protocol, as run)
| | DDQN | PPO |
|---|---|---|
| Code | `baseline_ddqn` (tutorial port), `train_baseline_ddqn.py` | `ppo_sb3` (SB3 2.9.2), `train_ppo.py` |
| Budget | 1,000,000 agent steps | 1,000,448 (977 × 1,024) |
| Key settings | gamma 0.9, lr 2.5e-4, batch 32, buffer 100k, learn every 3, sync 10k, linear eps 1.0 → 0.05 over 100k | 8 envs, n_steps 128, batch 256, 4 epochs, lr 2.5e-4 → 0, clip 0.1, ent 0.01, gamma 0.99, GAE 0.95, reward scale 1.0 |
| Shared | 1-1, default 9.1.0 reward, 2 actions `[[right],[right,A]]`, skip 4, 84×84×4 grayscale, tutorial CNN | same |
| Periodic eval | every 50k (+ after burn-in), 10 episodes, eps 0.05, mixed starts 0–30, seed 1000, greedy | same, `deterministic=True` |
| Final number (decision 5) | pooled episodes of the last 3 eval points (900k/950k/1M; 30 episodes) | same |
| Hardware | GTX 1080, CUDA; s0 alone, s1 + s2 side by side | GTX 1080, one run at a time |

## 1. Final number per protocol: last 3 eval points (1-1)
From `analysis/comparison.csv` (`analyze_runs.py`). Greedy DDQN, deterministic PPO.

| Run | Completion | Max x mean | Max x median | Share x>1000 | Mean default return | Distinct eps |
|---|---|---|---|---|---|---|
| DDQN s0 | 0.033 | 1147.6 | 1127.5 | 0.63 | 1059.1 | 29/30 |
| DDQN s1 | 0 | 980.0 | 816.5 | 0.47 | 893.9 | 25/30 |
| DDQN s2 | 0 | 926.8 | 898 | 0.43 | 839.9 | 28/30 |
| PPO s0 | 0 | 545.7 | 297 | 0.10 | 463.5 | 15/30 |
| PPO s1 | 0 | 624.0 | 679 | 0.13 | 540.1 | 15/30 |
| PPO s2 | 0 | 755.3 | 827.5 | 0.33 | 670.2 | 24/30 |

Per algorithm (n = 3 seeds; mean ± sample std; seed-bootstrap 95% CI of the mean, `seed_stats.json`):

| Metric | DDQN | PPO (deterministic) | DDQN − PPO (bootstrap 95% CI) |
|---|---|---|---|
| Completion rate | 0.011 ± 0.019 [0, 0.033] | 0 ± 0 | +0.011 [0, +0.033] |
| Max x mean | **1018.2 ± 115.2** [926.8, 1147.6] | **641.7 ± 105.9** [545.7, 755.3] | **+376.5 [+233.0, +519.9]** |
| Max x median | 947.3 ± 161.3 [816.5, 1127.5] | 601.2 ± 273.7 [297, 827.5] | +346.2 [+65.7, +650.3] |
| Share x > 1000 | 0.51 ± 0.11 | 0.19 ± 0.13 | +0.32 [+0.18, +0.47] |
| Mean default return | 930.9 ± 114.2 [839.9, 1059.1] | 558.0 ± 104.5 [463.5, 670.2] | +373.0 [+231.1, +515.0] |

Bootstrap: resample the 3 seed values with replacement (B = 20,000, numpy, rng seed 0), percentile
interval; a difference resamples each algorithm independently. **With n = 3 there are only 10
distinct resampled means per group, so these intervals are crude** (the CI of a mean can be no wider
than the min–max of the seeds). The robust statement is the ordering: all 3 DDQN seeds > all 3 PPO
seeds on mean max_x and return.

## 2. Final checkpoints, 30 episodes (1-1), and PPO deterministic vs sampled (decision 8)
The final checkpoints re-evaluated with `eval_generalization.py` (same protocol, 30 episodes = eval
seed 1000 episodes 0–29, CPU). This is the input for decision 8: PPO in both modes.

| Run | Mode | Completion | Max x mean | Median | Share x>1000 | Default return | Distinct |
|---|---|---|---|---|---|---|---|
| DDQN s0 | greedy | 0 | 970.5 | 1126.0 | 0.57 | 876.4 | 29 |
| DDQN s1 | greedy | 0 | 1008.4 | 714.5 | 0.37 | 919.1 | 30 |
| DDQN s2 | greedy | 0 | 1010.0 | 1138.0 | 0.63 | 919.6 | 30 |
| PPO s0 | deterministic | 0 | 543.2 | 297.0 | 0.13 | 463.1 | 26 |
| PPO s0 | sampled | 0 | 895.9 | 844.5 | 0.40 | 810.5 | 30 |
| PPO s1 | deterministic | 0 | 600.6 | 674.5 | 0.13 | 516.7 | 29 |
| PPO s1 | sampled | 0 | 874.1 | 850.0 | 0.40 | 790.1 | 29 |
| PPO s2 | deterministic | 0 | 964.8 | 898.0 | 0.47 | 873.2 | 28 |
| PPO s2 | sampled | 0 | 745.9 | 705.0 | 0.33 | 666.6 | 30 |
| Random (reference) | — | 0 | 844.6 | 722.0 | 0.40 | 748.1 | 29 |
| Always-right (reference) | — | 0 | 309.4 | 296.0 | 0 | 231.9 | 23 |

| Group (n = 3) | Max x mean: mean ± std [bootstrap 95% CI] | vs random 844.6 |
|---|---|---|
| DDQN final, greedy | 996.3 ± 22.3 [970.5, 1010.0] | +151.7 |
| PPO final, deterministic | 702.9 ± 228.6 [543.2, 964.8] | −141.7 |
| PPO final, sampled | 838.6 ± 81.0 [745.9, 895.9] | −5.9 |
| DDQN − PPO deterministic | +293.4 [+44.2, +452.6] | |
| DDQN − PPO sampled | +157.7 [+94.5, +249.8] | |
| PPO sampled − deterministic, per seed | +352.7 / +273.4 / −218.8 (mean +135.8 ± 309.7) | |

Reading for decision 8:
- Sampling helps 2 of 3 PPO seeds a lot and hurts s2, whose deterministic policy is the best PPO
  policy here (964.8). Deterministic PPO episodes are also less diverse in the periodic eval (15/30
  distinct for s0 and s1). So deterministic eval is not uniformly an under-estimate; it is a
  **different and higher-variance** measurement (std over seeds 228.6 vs 81.0).
- In both modes DDQN is ahead on the final checkpoints; with sampled PPO the gap roughly halves and
  PPO is at the random level on 1-1. The headline difference therefore depends on decision 8.
- The periodic training eval (sections 1 and 3) exists only for deterministic PPO; a sampled-mode
  learning curve would need a re-evaluation of the 20 saved PPO checkpoints per seed.
- The 30-episode final number for PPO s2 (964.8) differs from its last-3 number (755.3): different
  episodes (0–29 of one checkpoint vs 0–9 of three checkpoints). Single checkpoints are noisy.
- Check: episodes 0–9 of every re-evaluated DDQN checkpoint and of every deterministic PPO final are
  identical to that checkpoint's training-time eval episodes (stage-4 record, `extra_stats.json`).
- Supplement (not a protocol number): per DDQN seed, the checkpoint with the best 1-1 eval point
  (s0 950k, s1 650k, s2 800k; selected on 1-1 only) gives 1171.7 ± 175.2 over 30 episodes. That is biased, since episodes
  0–9 are the selection episodes. On the 20 held-out episodes it beats the final for 2 of 3 seeds (stage-4 report, section 4).

## 3. Learning curves, sample efficiency, training flags
![Eval mean max_x, completion, default return per eval point; training max_x rolling mean](../../experiments/stage-2-dqn-vs-ppo/2026-11-21_main-gtx1080-prelim/analysis/comparison.png)

Thick line = seed mean at each eval point, thin = one run; dotted = stage-1 random floor 661.7,
dashed = Always-Right 296 (both from stage 1, plotted by `analyze_runs.py`; the stage-2-evaluator
random reference is 844.6, section 4).

| Run | Eval mean max_x ≥ 1000 first at | First eval flag | First training flag | Training flags | Best training max_x | Training max_x, last 100 eps |
|---|---|---|---|---|---|---|
| DDQN s0 | 250,000 | 950,000 | 810,156 | 2 | 3161 | 949.3 |
| DDQN s1 | 650,000 | > 1,000,000 | 909,848 | 2 | 3161 | 1031.0 |
| DDQN s2 | 750,000 | > 1,000,000 | > 1,000,000 | 0 | 2749 | 1038.1 |
| PPO s0 | > 1,000,448 | > 1,000,448 | 688,856 | 1 | 3161 | 892.1 |
| PPO s1 | > 1,000,448 | > 1,000,448 | > 1,000,448 | 0 | 2012 | 925.9 |
| PPO s2 | > 1,000,448 | > 1,000,448 | > 1,000,448 | 0 | 2472 | 824.8 |

`>N` = not reached within the budget (censored, per protocol section 4). max_x 3161 is the flag.
- DDQN's eval curve separates from PPO's after ≈ 600k steps; before that the seed bands overlap.
  Single eval points are noisy (10 episodes): DDQN s0's crossing at 250k is one high point.
- The **training** max_x (rolling 100 episodes, with exploration / stochastic policy) is much closer:
  last 100 episodes DDQN 1006.1 ± 49.3 vs PPO 880.9 ± 51.5. PPO's stochastic training policy makes
  progress that its deterministic eval policy does not show, consistent with section 2.
- Hacking heuristics (`mario_common.hacking`): no run-level flag. Episode-level `jump_spam` is
  frequent for PPO s0/s1 eval episodes (129 / 475 flags vs 1 per DDQN run); heuristics, not proof.

## 4. Random floor and references
| Reference | 1-1 mean max_x | Source |
|---|---|---|
| Random, stage 1 (no perturbation, 3 seeds × 30, pooled 90) | 661.7 (median 695) | [`stage-1 report`](../stage-1-baseline/baselines-and-pilot.md) |
| Random, stage-2 evaluator (eps 0.05 + mixed starts, seed 1000, 30 eps) | **844.6** (median 722, share > 1000: 0.40) | this run's `eval_levels.csv` |
| Always-Right, stage 1 | 296 (every episode) | stage-1 report |
| Always-Right, stage-2 evaluator (30 eps) | 309.4 (median 296) | this run |

The protocol (section 4) asked for the random floor to be re-measured with the stage-2 evaluator;
it is 183 higher than the stage-1 floor. With the 2-action set random play always moves right, and
the eval perturbation adds a little diversity. Against this protocol-matched floor DDQN is ahead by
≈ +150 to +175 and deterministic PPO is below it.

## 5. Throughput (`summary.json` `totals`)
| Run | Wall time (s) | Training steps/s | Overall steps/s (incl. eval) | Periodic eval time (s) |
|---|---|---|---|---|
| DDQN s0 (alone) | 12,783.1 | 80.2 | 78.2 | 315.0 |
| DDQN s1 (side by side with s2) | 13,318.9 | 77.2 | 75.1 | 365.5 |
| DDQN s2 (side by side with s1) | 13,368.5 | 77.1 | 74.8 | 398.0 |
| PPO s0 | 2,270.9 | 535.1 | 440.5 | 393.0 |
| PPO s1 | 1,854.3 | 647.9 | 539.5 | 306.4 |
| PPO s2 | 1,522.7 | 788.2 | 657.0 | 249.7 |
| **DDQN mean ± std** | 13,156.8 ± 324.6 | 78.2 ± 1.8 | | |
| **PPO mean ± std** | 1,882.6 ± 374.9 | 657.1 ± 126.8 | | |

Two DDQN runs side by side cost only ≈ 4% per-run throughput (77 vs 80 steps/s), so on this PC two
DDQN seeds in parallel nearly halve the total time. PPO s0 was slower than s1/s2 for an unchecked
reason (note 4 of the experiment record).

## 6. What this does and does not show
- **Shows (preliminary):** with the proposed settings and 1M steps on 1-1, DDQN reaches further than
  PPO in evaluation for all 3 seeds and in both PPO eval modes, and DDQN's eval mean max_x crosses
  1000 within the budget while PPO's does not.
- **Does not show:** that DDQN is the better algorithm in general. Confounds that the unapproved
  decisions control: PPO at reward scale 1.0 (the pilot showed policy collapse; decision 9), gamma 0.9
  vs 0.99 (decision 2), the PPO eval mode (decision 8), constant clip 0.1 and 8 envs (decision 6).
  Each side keeps its standard hyperparameters (no tuning, protocol section 1).
- n = 3 seeds; bootstrap CIs over 3 values are crude. One level, default reward, 2 actions,
  deterministic emulator with an eps/random-start perturbation; one life per episode.
- Neither algorithm completes 1-1 reliably, so "completion rate" carries no comparison yet.

## 7. Next
1. Team decisions 1–9 (especially 8 and 9) — then either accept these runs as the stage-2 main runs
   or rerun on the node with the approved settings.
2. If decision 8 = "report both": re-evaluate the saved PPO checkpoints in sampled mode to get the
   sampled learning curve (CPU, ≈ 20 checkpoints × 3 seeds × 10 episodes).
3. Stage 3 on the better algorithm (DDQN under these settings); generalization numbers for these
   checkpoints: [`../stage-4-generalization/main-prelim-2026-11-21.md`](../stage-4-generalization/main-prelim-2026-11-21.md).

## Reproduce
Commands: experiment record README. Seed statistics:
`python A:\courses\reinforcement learning\project\runs\stage-4-generalization\main-gtx1080-prelim\report_stats.py`
(reads `training\comparison.csv` and `eval\summary.json` next to it, writes `stats\seed_stats.json`;
a copy is in the experiment record's `analysis/report_stats.py`).
