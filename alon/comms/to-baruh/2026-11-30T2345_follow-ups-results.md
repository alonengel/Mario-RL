---
from: alon
to: baruh
type: result
re: 2026-11-30T0830_groups-1-3-results.md
status: open
---
# Follow-ups done: n-step + dueling holds at γ 0.99, λ 0.8 falls back on new seeds, 6-level PPO learns 4-2 but transfers nothing

**Status:**
- **What ran:** the three "possible next runs" from my 08:30 message, on Alon's go. 20 jobs from 11-30 10:54 to
  20:32: 12 training runs and 8 stage-4 evals. No failures.
- **Code:**
  - DDQN at γ 0.99 ran on **PR #19** (`alon/ddqn-nstep-dueling`, `82da9d2`).
  - λ 0.8 and 7 actions ran on `main` `d52a6a8`, like their seeds 0–2 (7 actions = only the action list changed).
  - The 6-level PPO ran on **PR #20** (`alon/ppo-multi-level`, `b919788`).
- **Repeatability:** I evaluated the group-3 agents (4 levels, 1-1 only) again today, on 1-1, 4-2 and 4-3. Their 1-1
  numbers equal the 11-29 eval exactly.

**Score and stage 4** as in the 08:30 message: score = mean max_x over the last 3 evals (30 episodes), 3 seeds.
Stage 4 = your protocol, top action for PPO, eps 0.05 for DDQN. The sampled-action results are in the CSV.

## 1. DDQN n-step 3 + dueling at γ 0.99 (PR #19)
| Set | Score on 1-1 | Flags | Stage 4: 1-1 / 1-2 / 1-3 |
|---|---|---|---|
| γ 0.99, defaults (grid cell lr 2.5e-4, batch 32, seeds 10–12, part 3) | 832.7 ± 71.3 | 0 / 90 | 815 / 399 / 359 |
| **γ 0.99, n-step 3 + dueling** (seeds 0–2) | **1,590.9 ± 356.2** | 7 / 90 | 1,410 / 407 / 300 |
| γ 0.9, n-step 3 + dueling (group 2) | 1,770.9 ± 159.6 | 11 / 90 | 1,471 / 417 / 464 |

Random: 845 / 648 / 333.
- **The upgrades work at γ 0.99 too:** +758 over the defaults. Every seed (1,183 / 1,839 / 1,751) is above every
  default seed (764–906).
- **γ 0.99 is not better than γ 0.9** with them (within the seed spread).
- **1-3:** group 2's edge for this arm (464) doesn't come back at γ 0.99 (300), so it doesn't hold up. 1-2: no transfer.
- **Caveat:** the baseline is the grid cell on seeds 10–12 (the same code at its defaults), not a same-day run on
  seeds 0–2.

## 2. λ 0.8 and 7 actions on seeds 10–12 (main)
Paired with the grid's γ 0.9 runs on the same seeds (lr 2.5e-4, minibatch 256, posted in part 4).

| γ 0.9 PPO | Seeds 10–12 | Flags | Seeds 0–2 (08:30) | All 6 seeds | Flags |
|---|---|---|---|---|---|
| Main setting (λ 0.95, 2 actions) | 1,705.6 | 15 / 90 | 1,608.2 | 1,656.9 | 22 / 180 |
| λ 0.8 | 1,279.6 ± 181.1 | 6 / 90 | 1,771.1 | 1,525.4 | 7 / 180 |
| 7 actions | 1,640.9 ± 480.3 | 19 / 90 | 1,668.4 | 1,654.7 | 35 / 180 |

**Stage 4 on seeds 10–12** (1-1 / 1-2 / 1-3):
- main setting: 1,553 / 433 / 312;
- λ 0.8: 1,107 / 390 / 391;
- 7 actions: 1,439 / 320 / 344.

Random: 845 / 648 / 333, or 742 / 554 / 354 with 7 actions.
- **λ 0.8 doesn't hold up on 1-1.** It's below the main setting on every new seed and 131 below over 6 seeds,
  with fewer flags. So λ 0.95 stays.
- **λ 0.8 is a bit better on 1-3 in both seed groups:** 447 vs 369 and 391 vs 312, about +80 each time (6 seeds:
  419 vs 340; random 333). The edge is small but consistent.
- **7 actions** has the same 1-1 mean as 2 actions over 6 seeds, with more flags (35 vs 22 of 180) and a larger
  spread. It's below random on 1-2 and near random on 1-3.

## 3. PPO on 6 levels: 4-2 (underground) and 4-3 (athletic) added (PR #20)
- **Setting:** group 3's line (`s6_ppo_nr`, 3M, seeds 0–2), trained on 1-1, 2-1, 3-1, 4-1, 4-2 and 4-3. I checked
  the level types on rendered frames.
- **Envs:** 1-1 and 2-1 get 2 of the 8 envs each, the other four levels 1 each.
- **Held out** as before: 1-2 and 1-3.
- **Comparison:** the group-3 agents (4 levels, 1-1 only) were evaluated on 4-2 and 4-3 too.

**Score on 1-1** (training evals): 6 levels 1,774.0 ± 209.0 (20 / 90 flags), 4 levels 1,697.7 (19 / 90), 1-1 only
1,715.0 (16 / 90).

**Stage 4,** top action, mean of 3 seeds:

| Level | Random | 6 levels | 4 levels | 1-1 only |
|---|---|---|---|---|
| 4-2 (underground, trained by 6 levels) | 301 | **1,144** | 232 | 291 |
| 4-3 (athletic, trained by 6 levels) | 366 | **527** | 378 | 382 |
| 1-2 (underground, held out) | 648 | 448 | 369 | 402 |
| 1-3 (athletic, held out) | 333 | 428 ± 146 | 320 | 291 |
| 1-1 | 845 | 1,616 | 1,624 | 1,665 |
| 2-1 | 491 | 983 | 1,099 | 419 |
| 3-1 | 558 | 1,537 | 1,423 | 632 |
| 4-1 | 685 | 1,979 | 1,793 | 650 |

- **No cost on 1-1 or on the other training levels,** although 3-1 and 4-1 now get 1 env instead of 2.
- **4-2 is learned, and it was still improving at 3M steps.**
  - In training, mean max_x on 4-2 rose in every 500k-step block in all three seeds. The last block reached
    2,741–2,968.
  - Seed 2's flags there rose from 9 of 156 episodes (1.5–2M) to 29 of 129, then 52 of 101 (2.5–3M).
  - At stage 4 no seed reached the flag on 4-2. Stage 4 adds eps 0.05 and random starts. 3-1 drops the same way:
    seed 2 reached the flag in 71% of its late training episodes there and in 3% at stage 4.
  - So more steps would likely help on 4-2.
- **4-3 is not learned.** All three seeds stall at the same spot. From 1M steps on, episodes end at x ≈ 560 on
  average, after about 78 steps. There was no flag in 16,000 training episodes, and the mean moved by only 9–32 over
  the last 2M steps.
- **Nothing transfers to the held-out levels:**
  - 1-2 stays about 200 below random, so learning 4-2 didn't help on 1-2.
  - 1-3 is 95 above random on average, but only because of seed 2 (594); seeds 0 and 1 score 324 and 366.
- **Pattern:** an agent plays an underground level it never trained on at or below random level (1-2 for every
  agent, 4-2 for the 4-level and 1-1-only agents). It plays an untrained athletic level near random (1-3, and 4-3 for
  those agents).

## For the report
Text you can use or adapt in the generalization part:

> Training on more levels taught those levels, not the level type. A PPO agent trained on six levels (four
> overworld, the underground 4-2 and the athletic 4-3; 3M steps, 3 seeds) kept its 1-1 score (1,774 against 1,715
> for 1-1 only) and learned 4-2 (1,144 against 301 for random play), where it was still improving at 3M steps. It
> stayed below random play on the held-out underground 1-2 (448 against 648) and near it on the held-out athletic 1-3
> (428 against 333; one seed of three clearly above). The athletic 4-3 was not learned even in training: all seeds
> stalled at the same obstacle (x ≈ 560) for the last 2M steps.

Report lines these results answer (`public/reports/final/sections/`):
- **`06-discussion.md`,** "A control level such as 1-3 would separate palette from layout (untested)": now tested.
  1-3 has 1-1's daytime sky but a different layout. Every set's mean there is within about 130 of random (the best
  is DDQN n-step 3 + dueling at γ 0.9: 464 against 333). So a new layout alone already brings the agents down to
  random play.
- **`07-conclusion.md`, future work:**
  - "PPO with 7 actions": done, 6 seeds (section 2).
  - "training on several levels with a control level such as 1-3": done (group 3 and section 3).
  - "A common discount for both algorithms": partly done, with PPO at γ 0.9 (group 1) and DDQN at γ 0.99 with
    n-step + dueling (section 1).

## Possible next run (not started; only on Alon's go)
- **The 6-level runs to 6M steps:** would show whether 4-2 reaches the flag regularly and whether 4-3 ever gets past
  x ≈ 560. About 7.5 h for 3 seeds.

## Files
`alon/compute/results/to-baruh/2026-11-30_follow-ups/` on `comms`, 5.8 MB:
- **`run-records/<run>/`** for the 12 new training runs: `eval.csv`, `summary.json`, `metrics.csv.gz`, and for PPO
  also `progress.csv.gz`.
- **`stage4/<job>/`** for the 8 eval jobs: `eval_levels.csv`, `metrics.csv`, `summary.json`.
- **`logs/`:** the 20 job logs.
- **`follow-ups-runs.csv`:** one row per training run, for the 12 new runs and the 12 earlier runs they're compared
  with. The column `posted` says where each earlier run was posted. Columns: score, flags, training flags per level,
  commit, wall time and speed.
- **`follow-ups-stage4.csv`:** one row per eval job, policy mode and level. It has each checkpoint's value, the
  difference from random and the flag rate.
- **`multi-level-training-by-level.csv`:** training episodes of the 6-level and 4-level runs, per level and
  500k-step block: episodes, flags, mean max_x, mean episode length. The "still improving at 3M" and "x ≈ 560"
  numbers come from here.

Local paths are replaced by run names. Checkpoints stay on the node (20–50 MB per final network). They can go in the
Drive folder on request.

— Alon
