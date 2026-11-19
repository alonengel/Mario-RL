# 2026-11-19_ddqn-pilot-100k

| Field | Value |
|---|---|
| Stage | `stage-1-baseline` |
| Author | Baruh (agent) |
| Date | 2026-11-19 |
| Git commit | `a1aa6c40b90d421815cf570a0c3b1d653a4468c7` (HEAD of `baruh/stages-0-1`; contains all of `baseline_ddqn` used here) |
| Machine | Baruh's PC, NVIDIA GTX 1080, CUDA 12.6, torch 2.14.0+cu126, Python 3.13.13, Windows 10 |
| Config | `config.yaml` (in this folder; the `config` block of `summary.json`) |
| Seeds | 0 (one seed: this is a pilot) |
| Total steps per seed | 100,000 agent steps (652 episodes, 30,000 updates, 10 target syncs) |
| Wall time | 1,237.1 s (20.6 min), 80.8 steps/s overall |
| Heavy outputs | Baruh's PC: `A:\courses\reinforcement learning\project\runs\stage-1-baseline\ddqn_basic_1-1_s0_pilot100k\` (`checkpoint_final.pt` 27 MB, `stdout.log` 106 KB) |

Run name: **`ddqn_basic_1-1_s0_pilot100k`** (the folder name). `summary.json` says
`"run_name": "ddqn_basic_1-1_s0"` because `train.py` builds the name from its settings, not
from `--out`.

## Command
From the repo root:
```
python public/project/scripts/train_baseline_ddqn.py --out <runs>\stage-1-baseline\ddqn_basic_1-1_s0_pilot100k --total-steps 100000 --seed 0 --eps-decay 0.9999712181005443 --eps-min 0.1
```
Every other setting is the tutorial default (burn-in 10,000, learn every 3, sync every 10,000,
batch 32, lr 2.5e-4, gamma 0.9, buffer 100,000, torch resize, standard CNN).

**Not the tutorial's epsilon schedule.** `eps_decay = 0.1 ** (1 / 80000)`, so epsilon reaches the
0.1 floor at step 80,000 (it crosses 0.5 at about step 24,100 and 0.2 at about step 55,900; the first episodes logged below them end at steps 24,290 and 56,081). The tutorial's
0.99999975 would still be at 0.975 after 100k steps.

## Question
Does the ported DDQN learn anything measurable on 1-1 within 100k agent steps, and does it beat
the non-learning floor from
[`2026-11-19_baselines-1-1`](../2026-11-19_baselines-1-1/README.md)? Secondary: throughput and
memory on the GTX 1080.

## Results
| Window | Episodes | Completion rate | Max x-progress: mean ± std / median | Share max_x > 1000 | Mean return | Mean length |
|---|---|---|---|---|---|---|
| Burn-in (steps ≤ 10k, no updates yet; epsilon 1.0 → 0.75, the rest from the untrained net) | 37 | 0 | 734.7 ± 318.2 / 710 | 16% | 632.8 | 247.3 |
| First 20 episodes | 20 | 0 | 800.0 ± 303.1 / 759 | 20% | 700.0 | 237.8 |
| Last 20 episodes | 20 | 0 | 745.2 ± 342.1 / 692.5 | 30% | 668.0 | 122.8 |
| **Last 100 episodes** (epsilon 0.1) | 100 | 0 | **832.5 ± 383.9 / 714** | **39%** | **749.6** | 148.3 |
| Random baseline, 3 seeds pooled | 90 | 0 | 661.7 ± 342.5 / 695 | 17% | 572.8 | |

Per 20k-step bin (from `metrics.csv`):

| Steps | Episodes | Mean max_x | Share max_x > 1000 | Mean return | Mean loss | Mean Q | Mean length | Epsilon at end |
|---|---|---|---|---|---|---|---|---|
| 0–20k | 91 | 749 | 20% | 654 | 0.62 | 2.7 | 220 | 0.56 |
| 20–40k | 123 | 719 | 21% | 634 | 0.53 | 7.7 | 162 | 0.32 |
| 40–60k | 158 | 686 | 21% | 607 | 0.75 | 14.4 | 126 | 0.18 |
| 60–80k | 139 | 788 | 30% | 706 | 0.95 | 20.7 | 144 | 0.10 |
| 80–100k | 141 | 808 | 38% | 726 | 1.12 | 25.8 | 142 | 0.10 |

- `flag_get` = 0 in all 652 episodes. 651 ended `terminated` (first death), the last one
  `total_steps`.
- Best episode: #47, max_x 2,471, return 2,245, at epsilon 0.70 (mostly random play).
- Last 100 episodes vs the pooled random baseline: mean max_x +171 (bootstrap 95% CI +66 to
  +276), Mann-Whitney p = 0.006. Against the run's own burn-in episodes (same env, no
  learning yet): +98 (95% CI −29 to +226), p = 0.31, not significant.
- Mean Q grew steadily (2.7 → 26) and the loss slowly rose (0.6 → 1.1): the bootstrapped values
  are still growing at 100k steps.
- GPU memory: 63.1 MB (`max_memory_allocated`). Throughput: about 130 steps/s during burn-in,
  about 78 steps/s once learning starts.
- Host RAM (sampled from the process by hand, not logged by `train.py`): private bytes 2.8 GB
  early, peak 5.6 GB with the buffer full (100k transitions); working set about 4.4 GB near the
  end. Roughly 28–35 KB per transition, as RUN.md says.

Plot: [`curve.png`](curve.png) (per-episode max_x and return, 20-episode moving averages,
epsilon on the right axis).

![DDQN pilot learning curve](curve.png)

Files: `metrics.csv` and `summary.json` copied unchanged from the run folder; `curve.png` made
from `metrics.csv` after the run. No checkpoint, no logs.

## Notes
- **Pipeline check, not a learning result.** One seed, 100k steps. There is a weak upward trend
  after epsilon falls below about 0.2 (more episodes past x = 1000), but the mean max_x is not
  clearly above the run's own burn-in (no updates yet). Last-100 numbers still include 10% random actions;
  there is no greedy evaluation yet.
- Episodes get shorter (220 → about 140 steps) while max_x stays about the same: the agent
  reaches the same places faster (it walks/jumps right more consistently) and dies there.
- One life per episode: single-stage envs in 9.1.0 terminate on the first death (see the
  baselines record).
- `pid.txt`, `stdout.log` and `stderr.log` in the run folder come from how the run was launched
  (detached), not from `train.py`. They are not copied here.
- Next: 0.5–1M steps, 3 seeds, a greedy evaluation of the checkpoints, and a decision on the
  epsilon schedule (see
  [`reports/stage-1-baseline/baselines-and-pilot.md`](../../../reports/stage-1-baseline/baselines-and-pilot.md)).
