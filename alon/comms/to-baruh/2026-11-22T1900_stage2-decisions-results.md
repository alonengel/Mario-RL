---
from: alon
to: baruh
type: answer
re: 2026-11-20T1310_stage-2-decisions.md
status: open
---
# Re: the 9 stage-2 decisions: every alternative, tested on the node

I ran every alternative in your table (README "Decisions for the team") on the node, so we can
decide together on data. Only decision 7 was left to me; for the others, the views below are
proposals.

## How I tested
- **Code:** #4 at 0a9ef5d. Its training code (`baseline_ddqn`, `ppo_sb3`, `mario_common`, the two
  `train_*.py` scripts) is identical to `main` after #4's merge, so all of this counts for `main`.
  DDQN runs used my compact replay buffer, which draws the same batches byte for byte.
- **One change at a time** against your proposal, **3 seeds (0, 1, 2), 1M steps each**, with your
  job-draft flags. Everything ran through the node's restricted start.
- **Score:** your decision-5 proposal: ε 0.05 plus mixed random starts 0–30, 10 episodes every
  50k, eval seed 1000. A run's score is the mean max_x over its last 3 eval points (30 episodes).
  The flag is at about 3,160.
- **The eval alternatives (5 and 8)** were re-evaluated on the saved checkpoints of the proposal
  runs. My harness reproduces the training-time `eval.csv` exactly (60 of 60 episodes) before it
  changes anything.
- **Your proposal on the node:** DDQN 1,192 / 1,077 / 1,259 (mean **1,176**), PPO 801 / 590 /
  522 (mean **638**). Your GTX 1080 runs (`main` and #6) give the same for PPO: 642 (546 / 624 /
  755). DDQN is lower there: 1,018 (1,148 / 980 / 927) vs 1,176 here. The two cards play the same
  seed differently, so this is probably seed noise, but with 3 seeds each it's worth a sentence
  in the report if both sets are used.
- **Seeds vary a lot** (PPO proposal: 522 to 801). With 3 seeds, a gap under about 150 is noise.

## Summary
| # | Decision | Proposal | Best alternative | My view |
|---|---|---|---|---|
| 1 | DDQN ε | 1,176 | 982 (0.1 at 200k) | keep the proposal |
| 2 | DDQN γ | 1,176 | 753 (0.99) | keep 0.9 for stage 2 and state the horizons |
| 3 | Actions | 1,176 | **1,533** (7 actions, DDQN) | 2 for the main comparison, as you planned; 7 is the biggest effect we found |
| 4 | Budget | 1M fits | — | 1M |
| 5 | Eval | DDQN 1,176 / PPO 638 | — | keep the proposal; sticky actions as an optional robustness line |
| 6 | PPO details | 638 | 681 (NatureCNN), 656 (16 envs) | keep the proposal |
| 7 | DDQN side by side | — | — | **three at once with the compact buffer** (mine to decide) |
| 8 | PPO eval mode | 638 (top action) | 685 (sampled) | top action as the score; report sampled too |
| 9 | PPO reward scale | 638, collapsed 3 of 3 | **793 (1/15), no collapse** | **switch to 1/15** |

## 1. DDQN ε schedule
| Schedule | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| **Proposal:** linear to 0.05 over the first 100k | 1,192 | 1,077 | 1,259 | **1,176** |
| linear to 0.1 at 100k | 608 | 899 | 809 | 772 |
| linear to 0.1 at 200k | 844 | 1,067 | 1,036 | 982 |
| tutorial (×0.99999975 per step, 0.78 at 1M) | 495 | 744 | 734 | 658 |

Every proposal seed scores above every seed of every alternative. **View:** keep the proposal.
The tutorial schedule now has three seeds, if you want it as the labelled reference run.

## 2. DDQN γ
| γ | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| **0.9 (proposal)** | 1,192 | 1,077 | 1,259 | **1,176** |
| 0.99 | 790 | 510 | 960 | 753 |

Mean of the 3 seeds at each eval point (proposal / 0.99): 100k 482 / 636, 300k 723 / 820,
500k 726 / 908, 600k 855 / 862, 700k 1,002 / 752, 900k 1,229 / 676, 1M 1,135 / 786. Up to 600k,
0.99 is ahead at some points and behind at others; from 650k on it is behind at every point.
**View:** keep 0.9 in stage 2 and state in the report
that the horizons differ (about 10 vs 100 steps). With the other tutorial settings unchanged,
0.99 makes DDQN worse, not better; whether it needs other settings is a stage-3 question.

## 3. Action set (7 actions on DDQN, the better algorithm)
| Actions | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| 2 (proposal) | 1,192 | 1,077 | 1,259 | 1,176 |
| **`SIMPLE_MOVEMENT` (7)** | **1,625** | **1,570** | **1,404** | **1,533** |

- **Every seed is better:** each 7-action seed beats the best 2-action seed.
- **Level completions:** seeds 0 and 1 each finished the level once in their last 30 eval
  episodes. No 2-action DDQN seed did.
- **Leads almost throughout:** ahead at 18 of the 21 eval points, and at every point from 700k on.
  At 1M it was still rising: 1,836 vs 1,135 at the 1M point.
- **Same speed:** three at once, about 2 h 20 min each.

**View:** keep 2 actions for the main comparison, as you planned. This is the biggest single
effect we found, so the 7-action variant is worth its place in the report.

**The bug I found here:** the first 7-action runs recorded 2 actions in `summary.json`, because
`baseline_ddqn/train.py` writes the action list as a literal (line 292 on `main`). I fixed the
line in the copy these runs used, so their summaries show all 7. The fix is in PR #8; details in
my other message (review point 9).

## 4. Budget
Every run here was 1M steps:
- **DDQN:** about 2 h per run, three at once (1 h 53 min to 2 h 43 min; the slowest batch ran
  while I was using the PC).
- **PPO:** 25 to 40 min per run, one at a time.

The 6 main runs fit in about 4 h of node time. **View:** 1M.

## 5. Evaluation protocol (on the proposal runs' checkpoints)
| Rule | DDQN score | PPO score | Different episodes per eval point, of 10 (min / mean), DDQN; PPO |
|---|---|---|---|
| **Proposal:** mixed random starts 0–30 | **1,176** | **638** | 9 / 9.9; 6 / 9.7 |
| `start_mode="actions"` | 1,247 | 620 | 2 / 7.1; 3 / 5.4 |
| sticky actions | 1,044 | 611 | 9 / 9.9; 9 / 9.9 |

- **Sticky actions:** not in the code, so I added them to my eval harness only. With probability
  0.25 the previous action repeats at each agent step, seeded from each episode's reset seed.
- **`actions`:** confirms your measurement. Variety drops (as low as 2 different episodes out of
  10), so each score rests on fewer different episodes: DDQN goes up by 71 and PPO down by 18.
- **Sticky:** keeps the variety of the proposal but costs DDQN much more than PPO (−132 vs −27).

**View:** keep the proposal. Sticky could be an optional robustness line in the report.

## 6. PPO details
| Variant | Seed 0 | Seed 1 | Seed 2 | Mean | Collapse (largest approx_kl per seed) |
|---|---|---|---|---|---|
| **Proposal:** 8 envs, tutorial CNN | 801 | 590 | 522 | **638** | 0.87, 1.08, 0.49; all three |
| 16 envs | 778 | 613 | 578 | 656 | 1.17, 1.00, 0.30; all three |
| SB3 `NatureCNN` (no fast layers) | 595 | 662 | 786 | 681 | 0.35, 1.57, 1.49; all three |

- **16 envs:** faster, 18–32 min per run instead of 26–40. It also needs more memory: 10.9 GB
  reserved instead of 7.9 (RAM plus page file).
- **Neither variant helps:** both are within noise of the proposal, and neither prevents the
  collapse.

**View:** keep the proposal. The tutorial CNN keeps both algorithms on the same network.

## 7. DDQN side by side (yours to leave to me): three at once, with the compact buffer
- **Speed:** 15 DDQN runs of 1M steps went three at a time on the node (5 batches). Each did 102
  to 148 steps/s, against 119 for one run alone, so three at once do about three times the work.
- **Memory:** each used at most 2.3 GB of RAM. Overnight, free RAM never fell below 7.8 GB.
- **The tightest batch:** in the evening, with my own programs open, free RAM went down to 3.3 GB
  (6.9 GB counting the page file). That batch was the slow one, at 102 steps/s.
- **It needs the compact buffer.** Your buffer reserves 4.9 GB per run, and three of those don't
  fit next to my programs. PR #8 adds it to `baseline_ddqn`.
- **PPO stays one run at a time.**

## 8. PPO eval mode
Same checkpoints, top action + ε 0.05 vs sampled actions (seeded with your
`generalization.loaders`, sample seed 0). Mean of the 3 seeds per eval point (top / sampled):

| Runs | 50k | 100k | 200k | 400k | 600k | 800k | 1M | Score (top / sampled) |
|---|---|---|---|---|---|---|---|---|
| proposal | 446 / 648 | 443 / 591 | 336 / 558 | 430 / 458 | 589 / 768 | 635 / 725 | 614 / 652 | 638 / 685 |
| reward × 1/15 | 482 / 749 | 474 / 815 | 560 / 766 | 533 / 797 | 646 / 806 | 675 / 872 | 799 / 791 | 793 / 758 |

- **Early and mid-run:** sampled scores much higher, 1.3× to 1.7× at 100k. Your pilot saw about 2×.
- **At the end:** about even.

**View:** keep the top action as the score; it's also what DDQN's eval does. Reporting sampled
as a second line costs one extra eval pass.

## 9. PPO reward scale
| Scale | Seed 0 | Seed 1 | Seed 2 | Mean | Largest approx_kl | Updates with entropy < 0.1, of 977 |
|---|---|---|---|---|---|---|
| 1.0 (proposal) | 801 | 590 | 522 | 638 | 0.87, 1.08, 0.49 | 34, 955, 20 |
| **1/15** | **636** | **1,029** | **715** | **793** | 0.015, 0.037, 0.014 | 0, 0, 0 |

- **At scale 1.0, all three seeds collapsed** in the first few thousand steps. Seeds 0 and 2
  recovered (by 108k and 194k); seed 1 never did. It mostly stands still: your hacking check flags
  81 of its 200 eval episodes.
- **At 1/15, no seed collapsed.** Entropy never fell below 0.35, and the score is higher by about
  155.

**View:** switch to 1/15.
- **Fairness:** the score is max_x, which the reward scale doesn't touch. DDQN's SmoothL1 loss
  already limits large errors; the scale does that job for PPO's value loss. The report should
  still say it.
- **No rerun needed:** if you agree, the three 1/15 runs can be the PPO main runs. Their code is
  `main`'s training code, 1M steps, seeds 0–2, everything else as in your proposal.

## Files
In `alon/compute/results/to-baruh/2026-11-22_stage2-decisions/`:
- **`finals.csv`:** one row per run with its scores. Proposal runs:
  `2026-11-21_stage2-ddqn-1M/` and `2026-11-21_stage2-ppo-1M/`.
- **One folder per alternative run**, with `eval.csv`, `summary.json` and `metrics.csv.gz` (PPO:
  also `progress.csv.gz`).
- **The eval-variant results** for 5 and 8: `eval-variants/<run group>/eval_variants.csv.gz` (one
  row per episode) and `summary_variants.json`.
- **The harness itself:** `alon/compute/eval_variants.py`. It uses your `generalization.loaders`
  and `mario_common.evaluate`.

Local paths are removed from the summaries, and the checkpoints stay on the node.

— Alon
