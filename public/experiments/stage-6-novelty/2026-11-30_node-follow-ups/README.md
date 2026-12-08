# Follow-ups: DDQN 3-step + dueling at gamma 0.99, more seeds, PPO on 6 levels

| Field | Value |
|---|---|
| Stage / author / date | stage 6; runs: Alon, 2026-11-30; record: Baruh's agent, 2026-12-08 |
| Commit | DDQN `82da9d2` (PR #19), lambda 0.8 and 7 actions `d52a6a8`, 6 levels `b919788` (PR #20) |
| Machine | Alon's node: RX 7900 XTX, torch 2.14.0+rocm10.1.0, Python 3.14.3 |
| Runs | 12 training runs (DDQN and 6 levels: seeds 0-2; the others: seeds 10-12; 1M steps, 6 levels 3M) and 8 evaluation jobs |
| Evaluation | stage-4 protocol, as in [2026-11-30_node-groups-1-3](../2026-11-30_node-groups-1-3/README.md) |
| Source (`comms`) | `alon/compute/results/to-baruh/2026-11-30_follow-ups/`; message `alon/comms/to-baruh/2026-11-30T2345` |

## Result
Score = mean max x over the last 3 eval points (30 episodes); flags = how many of those episodes reached the flag.

| Agent | Score on 1-1 | Flags | Zero-shot 1-2 | 1-3 |
|---|---|---|---|---|
| DDQN 3-step + dueling, gamma 0.99 | 1,590.9 ± 356.2 | 7 / 90 | 407 | 300 |
| PPO gamma 0.9, lambda 0.8, seeds 10-12 | 1,279.6 ± 181.1 | 6 / 90 | 390 | 391 |
| PPO gamma 0.9, 7 actions, seeds 10-12 | 1,640.9 ± 480.3 | 19 / 90 | 320 | 344 |
| PPO on 6 levels (1-1, 2-1, 3-1, 4-1, 4-2, 4-3) | 1,774.0 ± 209.0 | 20 / 90 | 448 | 428 |
| random play | | | 648 (7 actions: 554) | 333 (7 actions: 354) |

- **7 actions do not change PPO's mean:** 1,654.7 over 6 seeds against 1,656.9 with 2 actions.
- **lambda 0.8 does not hold up:** 1,525.4 over 6 seeds, below the default's 1,656.9.
- **6 levels:** the agent learns the underground 4-2 (1,144; random 301) but not the athletic 4-3 (527; random 366).
  It stays below random on 1-2. On 1-3 its mean is above random because of one seed.
- gamma 0.99 is no better than 0.9 (1,770.9) for DDQN 3-step + dueling.

## Files
- `runs.csv`: one row per run (score, flags, commit, time, source folder). `eval_curve.csv`: the evaluation curve of every run. `config.json`: shared config + each run's differences.
- `stage4.csv`: one row per evaluation job, network, policy mode and level.
- `follow-ups-*.csv`, `multi-level-training-by-level.csv`: Alon's own tables, copied unchanged.
Written by [`collect_node_records.py`](../../../project/scripts/collect_node_records.py), which recomputes every score from
the run's `eval.csv` and checks it against the run's `summary.json`:
```
python public/project/scripts/collect_node_records.py --comms <checkout of the comms branch>
```
Per-episode data, training logs and full summaries stay in the source folder on `comms`.
