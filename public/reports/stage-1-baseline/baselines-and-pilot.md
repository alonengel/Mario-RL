# Stage-1 baseline: the floor and the first 100k-step DDQN pilot

Stage: stage-1-baseline · Author: Baruh (agent) · Date: 2026-11-19 · Commit: `a1aa6c40b90d421815cf570a0c3b1d653a4468c7`

## Summary
We measured the floor on 1-1 with three non-learning policies (Random, Always-Right,
Always-Right+Jump) on exactly the DDQN's env and action set, then ran one 100k-step pilot of the
ported tutorial DDQN on the GTX 1080. No policy and no DDQN episode finished the level. The fixed
policies die at the first Goomba (x = 296); random play reaches a mean max_x of about 660. After
100k steps the DDQN's last 100 episodes reach a mean max_x of 833, above the random floor
(+171, 95% CI +66 to +276), but not clearly above the same run's own pre-learning burn-in
(+98, CI −29 to +226). With one seed and 10% exploration still on, this is **a working pipeline
with at most a weak learning signal**, not a result. The tutorial's epsilon schedule is far too
slow for our budgets, so the schedule is an open decision for stage 2.

## Setup
- Env: `SuperMarioBros-1-1-v0` (gym-super-mario-bros 9.1.0, default reward), actions
  `[[right], [right, A]]`, frame skip 4, grayscale, 84x84 torch resize, stack 4. Same for all
  runs. **One life per episode:** single-stage envs terminate on the first death
  (`_get_terminated()` returns `_is_dying or _is_dead or _flag_get`).
- Baselines: 30 episodes per policy and seed, cap 2,000 agent steps. Random with seeds 0, 1, 2;
  the two fixed policies with seed 0 (they are deterministic).
- DDQN pilot: tutorial hyperparameters (burn-in 10k, learn every 3, sync every 10k, batch 32,
  lr 2.5e-4, gamma 0.9, buffer 100k), 100k agent steps, seed 0, **epsilon decayed to 0.1 by step
  80k** (not the tutorial's schedule).
- Machine: Baruh's PC, GTX 1080, CUDA 12.6, torch 2.14.0+cu126, Python 3.13.13, Windows 10.
- Experiment records:
  - [../../experiments/stage-1-baseline/2026-11-19_smoke-run/](../../experiments/stage-1-baseline/2026-11-19_smoke-run/README.md)
    (pipeline check, see [smoke-run-2026-11-19.md](smoke-run-2026-11-19.md))
  - [../../experiments/stage-1-baseline/2026-11-19_baselines-1-1/](../../experiments/stage-1-baseline/2026-11-19_baselines-1-1/README.md)
  - [../../experiments/stage-1-baseline/2026-11-19_ddqn-pilot-100k/](../../experiments/stage-1-baseline/2026-11-19_ddqn-pilot-100k/README.md)

## Results

### The floor (non-learning baselines, 1-1)
| Policy / seed | Completion rate | Max x-progress: mean ± std / median / max | Mean return ± std | Mean length | Distinct episodes |
|---|---|---|---|---|---|
| Random s0 | 0.00 | 633.2 ± 326.8 / 692.5 / 1414 | 545.6 ± 301.0 | 175.2 | 22/30 |
| Random s1 | 0.00 | 793.9 ± 347.6 / 722.5 / 1418 | 695.4 ± 318.8 | 239.4 | 29/30 |
| Random s2 | 0.00 | 558.2 ± 308.5 / 296 / 1140 | 477.3 ± 283.3 | 145.3 | 18/30 |
| **Random, pooled (90 episodes)** | **0.00** | **661.7 ± 342.5 / 695 / 1418** | **572.8 ± 314.8** | | |
| Random, mean ± sample std (n−1) of the 3 seed means | 0.00 | 661.7 ± 120.4 | 572.8 ± 111.5 | | |
| Always-Right s0 | 0.00 | 296 (every episode) | 231.0 | 40.0 | 1/30 |
| Always-Right+Jump s0 | 0.00 | 296 (every episode) | 231.0 | 40.0 | 1/30 |

- The fixed policies are effectively one episode each: the emulator is deterministic. Holding A
  gives only one jump (A has to be released to jump again), so Always-Right+Jump plays exactly
  like Always-Right after landing and dies at the same Goomba at agent step 40.
- Random gets past the first Goomba in 62% of episodes and past x = 1000 in 17%.
- The spread between seeds is large (seed-2 median 296 vs about 700 for seeds 0 and 1). Compare
  learned agents with the pooled 90 episodes and use ≥ 3 seeds.

### The pilot vs the floor
| | Episodes | Completion | Mean max_x ± std | Median max_x | Share max_x > 1000 | Mean return |
|---|---|---|---|---|---|---|
| Always-Right | 1 (×30) | 0 | 296 | 296 | 0% | 231.0 |
| Random (pooled) | 90 | 0 | 661.7 ± 342.5 | 695 | 17% | 572.8 |
| DDQN pilot, burn-in (≤ 10k steps, no updates) | 37 | 0 | 734.7 ± 318.2 | 710 | 16% | 632.8 |
| DDQN pilot, 80–100k steps (epsilon 0.1) | 141 | 0 | 807.8 ± 389.6 | 706 | 38% | 725.7 |
| **DDQN pilot, last 100 episodes** | 100 | 0 | **832.5 ± 383.9** | 714 | **39%** | 749.6 |

**Does DDQN beat Random / Always-Right on max_x within 100k steps?**
- **Always-Right: yes, clearly.** 78% of the last 100 episodes get past x = 296.
- **Random: weakly.** Last-100 mean max_x is +171 above the pooled random floor (bootstrap 95% CI
  +66 to +276; Mann-Whitney p = 0.006), and the share of episodes past x = 1000 doubles (17% →
  39%). The median barely moves (695 → 714).
- **But not convincingly against the same run's burn-in** (+98, CI −29 to +226, p = 0.31). The
  burn-in is the better control: same env, same seed stream, just no learning. One seed, so the
  random-floor comparison can also be a seed effect.
- No completion, and the last-100 window still takes 10% random actions. There is no greedy
  evaluation yet.

![DDQN pilot learning curve: max_x and return per episode with 20-episode moving averages, and epsilon](../../experiments/stage-1-baseline/2026-11-19_ddqn-pilot-100k/curve.png)

Per 20k-step bin:

| Steps | Episodes | Mean max_x | Share > 1000 | Mean return | Mean loss | Mean Q | Mean length | Epsilon at end |
|---|---|---|---|---|---|---|---|---|
| 0–20k | 91 | 749 | 20% | 654 | 0.62 | 2.7 | 220 | 0.56 |
| 20–40k | 123 | 719 | 21% | 634 | 0.53 | 7.7 | 162 | 0.32 |
| 40–60k | 158 | 686 | 21% | 607 | 0.75 | 14.4 | 126 | 0.18 |
| 60–80k | 139 | 788 | 30% | 706 | 0.95 | 20.7 | 144 | 0.10 |
| 80–100k | 141 | 808 | 38% | 726 | 1.12 | 25.8 | 142 | 0.10 |

- Max_x is flat at 690–810 for the whole run. The only trend is the tail: more episodes get past
  x = 1000 once epsilon is below about 0.2.
- Episodes get shorter (220 → about 140 steps) while max_x stays the same: the agent reaches the
  same places faster and dies there.
- Mean Q rises from 2.7 to 26 and the loss from 0.6 to 1.1. The values are still growing; with
  gamma 0.9 and up to +60 reward per agent step (+-15 per frame, 4 frames) the fixed point is far
  above 26, so this is expected,
  not divergence (yet).
- The best episode (max_x 2,471, return 2,245, #47) happened at epsilon 0.70, i.e. by luck.

### The epsilon schedule (open decision for stage 2)
| Schedule | `eps_decay` per step | Epsilon at 100k | at 500k | at 1M | Steps to reach 0.1 |
|---|---|---|---|---|---|
| Tutorial | 0.99999975 | 0.975 | 0.882 | 0.779 | about 9.2M |
| Pilot (this run) | 0.1^(1/80000) = 0.99997122 | 0.100 (floor) | 0.100 | 0.100 | 80k |

With the tutorial schedule a 0.5–1M-step run is still more than 75% random at the end, so its
learning curve would mostly measure random play. The pilot's schedule reached the floor at 80%
of a 100k budget. For stage 2 we need one rule for both algorithms' budgets. Options:
1. **Decay over a fixed fraction of the budget** (e.g. reach 0.1 at 10–20% of total steps, the
   common DQN practice; SB3's default is 10% with a final 0.05). Needs a `--eps-decay-steps`
   flag (or computing `eps_decay` from it, as done here by hand).
2. **Fixed number of steps** (e.g. reach 0.1 at 100k or 200k, whatever the budget).
3. **Keep the tutorial schedule** for the "faithful reproduction" row only, and label it.

We suggest option 1 or 2 for every stage-2 DQN run, and the tutorial schedule at most as one
labelled reference run. The team has to decide.

### Throughput and memory (GTX 1080, Windows)
| | Value |
|---|---|
| DDQN, overall | 80.8 agent steps/s (100k steps in 1,237 s) |
| DDQN, burn-in only (no updates) | about 130 steps/s |
| DDQN, learning phase (1 update / 3 steps) | about 78 steps/s |
| Baselines (CPU only, no network; ran alongside the pilot) | 110–114 steps/s |
| GPU memory | 63.1 MB (`max_memory_allocated`) |
| Host RAM | 2.8 GB private bytes early, **5.6 GB peak** with the buffer full (100k transitions); working set about 4.4 GB. About 28–35 KB per transition |
| Projected time | 1M steps ≈ 3.6 h per seed; 3 seeds ≈ 11 h one after another |

The updates cost about 40% of the time (130 → 78 steps/s); the rest is the emulator, the
preprocessing and acting. The GPU is far from busy (63 MB). The baselines ran **at the same
time** as the first 3 minutes of the pilot (14:15–14:18 vs 14:14–14:35 UTC), so both speeds in
that window are a bit low and the baseline figure is not a clean benchmark. RAM was sampled by
hand from the process; `train.py` does not log it.

## Limitations
- One DDQN seed, 100k steps. The burn-in comparison is not significant. Nothing here says DDQN
  learns 1-1; it says the code runs and the numbers are sensible.
- The pilot's epsilon schedule is not the tutorial's, so this run is not a faithful reproduction
  of the tutorial's training curve.
- No greedy (epsilon = 0) evaluation. Training-time episodes mix in 10% random actions, which
  can both help and hurt max_x.
- One life per episode (env default for single-stage envs), so numbers are not comparable with
  results that count 3 lives.
- The 9.1.0 reward differs from the tutorial's; we judge by max_x and completion, and report
  return only as a secondary number.
- The baseline evaluator was not committed when it ran (recorded commit `a1aa6c4` lacks it); it
  lands in the same PR as these records.
- Always-Right+Jump is not a real jumping baseline (see above).

## Next (recommendations for stage 2)
1. **Decide the epsilon schedule** (see above) before any 0.5–1M-step run, and add a
   `--eps-decay-steps` (or `--exploration-fraction`) flag to `train.py` so it is set by budget, not
   by a hand-computed `eps_decay`.
2. **Add greedy evaluation.** Every N steps (e.g. 50k), or from the saved checkpoints, play
   10–30 episodes at epsilon 0 (or 0.05) and log them separately. A `--checkpoint` policy in
   `evaluate_baselines.py` would reuse the same metrics as the floor.
3. **Run the stage-1 DDQN at 0.5–1M steps × 3 seeds** (about 11 h on the GTX 1080 for 1M; RAM
   allows two runs side by side on 32 GB). Compare with the pooled random floor and with the
   run's own burn-in, and report the share of episodes past fixed x marks (296, 1000, 2000)
   besides the mean, since the tail moves first.
4. **Gamma.** 0.9 is a short horizon (about 10 agent steps = 40 frames) for a sparse "get far"
   objective. Worth one variant at 0.99 in the limited tuning of stage 3, not before the
   comparison in stage 2.
5. **Small fixes:** a `--run-name` flag (or derive it from `--out`) so `summary.json` matches the
   folder; log peak RAM in `summary.json`; a real jumping baseline (alternate the two actions, or
   jump every k steps).
6. **Stage-1 open item:** `--fast-layers` on ROCm (Alon's RX 7900 XTX).
