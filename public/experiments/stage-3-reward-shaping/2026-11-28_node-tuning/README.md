# Tuning on the node: discount, learning rate, minibatch

| Field | Value |
|---|---|
| Stage / author / date | stage 3 (decision 5, tuning); runs: Alon, 2026-11-27/28; record: Baruh's agent, 2026-12-08 |
| Commit | `d52a6a8` |
| Machine | Alon's node: RX 7900 XTX, torch 2.14.0+rocm10.1.0, Python 3.14.3 |
| Runs | 48 runs, level 1-1, default reward, 1M steps, seeds 10-12: 18 DDQN at gamma 0.99, 30 PPO at reward 1/15 |
| Source (`comms`) | `alon/compute/results/to-baruh/2026-11-27_unattended-part1/`, `2026-11-28_unattended-part2/`, `-part3/`, `-part4/`; messages `alon/comms/to-baruh/2026-11-27T1410`, `2026-11-28T0155`, `T1300`, `T2330` |

The PPO grid has 36 runs. Its other 6 (gamma 0.99, seed 10) are the 2026-11-26 screen, recorded in
`stage-6-novelty/2026-11-26_node` (branch `baruh/tuning-novelty-results`). They are in `ppo-tuning-grid.csv` and
in the table below, not in `runs.csv`. The DDQN grid at gamma 0.9 ran on the GTX 1080 (`2026-11-26_tuning-gtx1080`, same branch).

## Result
Score = mean max x over the last 3 eval points (30 episodes); flags = how many of those episodes reached the flag. Mean ± SD of 3 seeds.

| PPO: lr | Minibatch | gamma 0.9 | Flags | gamma 0.99 | Flags |
|---|---|---|---|---|---|
| 1e-4 | 128 | 1,605.9 ± 214.0 | 11 / 90 | 630.9 ± 35.0 | 0 / 90 |
| 1e-4 | 256 | 1,152.5 ± 57.3 | 0 / 90 | 597.6 ± 27.5 | 0 / 90 |
| 2.5e-4 | 128 | **1,922.1 ± 179.8** | 22 / 90 | 949.5 ± 243.1 | 0 / 90 |
| 2.5e-4 | 256 (main setting) | 1,705.6 ± 420.5 | 15 / 90 | 696.5 ± 56.1 | 0 / 90 |
| 5e-4 | 128 | 1,704.6 ± 215.9 | 10 / 90 | 1,442.1 ± 163.5 | 0 / 90 |
| 5e-4 | 256 | 1,732.6 ± 56.0 | 7 / 90 | 631.7 ± 32.3 | 0 / 90 |

| DDQN, gamma 0.99: lr | Batch 32 | Batch 64 |
|---|---|---|
| 1e-4 | 864.1 ± 150.2 | 792.8 ± 273.7 |
| 2.5e-4 | 832.7 ± 71.3 | 856.5 ± 194.8 |
| 5e-4 | 841.2 ± 63.6 | 882.6 ± 221.2 |

- **The discount matters a lot for PPO:** gamma 0.9 is higher in all 6 settings (+263 to +1,101).
- **The DDQN grid is flat** at gamma 0.99: no setting stands out, no flags.

## Limits
- The best PPO cell is the best of 12, so its 1,922 is probably optimistic. The order of the top gamma-0.9 cells is
  not settled.
- 1-1 only. No setting was chosen on 1-2 or 1-3.

## Files
- `runs.csv`: one row per run (score, flags, commit, time, source folder). `eval_curve.csv`: the evaluation curve of every run. `config.json`: shared config + each run's differences.
- `ppo-tuning-grid.csv`: Alon's table of all 36 PPO runs, copied unchanged.
Written by [`collect_node_records.py`](../../../project/scripts/collect_node_records.py), which recomputes every score from
the run's `eval.csv` and checks it against the run's `summary.json`:
```
python public/project/scripts/collect_node_records.py --comms <checkout of the comms branch>
```
Per-episode data, training logs and full summaries stay in the source folder on `comms`.
