# Course follow-ups: gamma 0.9 PPO, n-step + dueling DDQN, PPO on several levels

| Field | Value |
|---|---|
| Stage / author / date | stage 6; runs: Alon, 2026-11-29/30; record: Baruh's agent, 2026-12-08 |
| Commit | group 1 `d52a6a8` (7 actions: only the action list changed), group 2 `82da9d2` (PR #19), group 3 `b919788` (PR #20) |
| Machine | Alon's node: RX 7900 XTX, torch 2.14.0+rocm10.1.0, Python 3.14.3 |
| Runs | 33 training runs, seeds 0-2 (groups 1 and 2: 1M steps on 1-1; group 3: 3M steps) and 18 zero-shot evaluation jobs |
| Evaluation | stage-4 protocol: final network, 30 episodes per level, seed 1000, eps 0.05, mixed starts |
| Source (`comms`) | `alon/compute/results/to-baruh/2026-11-30_groups-1-3/`; message `alon/comms/to-baruh/2026-11-30T0830` |

## Result
Score = mean max x over the last 3 eval points (30 episodes); flags = how many of those episodes reached the flag. 1-2 and 1-3 were only evaluated, never trained or tuned on. PPO: top action.

| Group | Agent | Score on 1-1 | Flags | Zero-shot 1-2 | 1-3 |
|---|---|---|---|---|---|
| 1 | PPO gamma 0.9, reward 1/15 | 1,608.2 ± 458.3 | 7 / 90 | 400 | 369 |
| 1 | + reward normalization | 1,566.4 ± 52.5 | 6 / 90 | 438 | 391 |
| 1 | GAE lambda 0.8 | 1,771.1 ± 196.0 | 1 / 90 | 446 | 447 |
| 1 | GAE lambda 1.0 | 1,242.2 ± 107.4 | 1 / 90 | 387 | 309 |
| 1 | 7 actions | 1,668.4 ± 514.0 | 16 / 90 | 369 | 347 |
| 2 | DDQN, same code, defaults | 848.7 ± 79.2 | 0 / 90 | 472 | 318 |
| 2 | DDQN dueling | 940.2 ± 78.2 | 0 / 90 | 382 | 368 |
| 2 | DDQN 3-step | 1,677.5 ± 365.9 | 9 / 90 | 380 | 415 |
| 2 | DDQN 3-step + dueling | **1,770.9 ± 159.6** | 11 / 90 | 417 | 464 |
| 3 | PPO on 1-1, 2-1, 3-1, 4-1 | 1,697.7 ± 200.1 | 19 / 90 | 369 | 320 |
| 3 | PPO on 1-1 only (control) | 1,715.0 ± 322.0 | 16 / 90 | 402 | 291 |
| | random play | | | 648 (7 actions: 554) | 333 (7 actions: 354) |

- 3-step returns lift DDQN by about 830; dueling alone is within the noise.
- Training on 4 levels costs nothing on 1-1 but does not help on the unseen levels.
- Every agent is below random play on 1-2.
- lambda 0.8 did not hold up on new seeds: [2026-11-30_node-follow-ups](../2026-11-30_node-follow-ups/README.md).

## Files
- `runs.csv`: one row per run (score, flags, commit, time, source folder). `eval_curve.csv`: the evaluation curve of every run. `config.json`: shared config + each run's differences.
- `stage4.csv`: one row per evaluation job, network, policy mode and level.
- `groups-1-3-*.csv`: Alon's own tables, copied unchanged.
Written by [`collect_node_records.py`](../../../project/scripts/collect_node_records.py), which recomputes every score from
the run's `eval.csv` and checks it against the run's `summary.json`:
```
python public/project/scripts/collect_node_records.py --comms <checkout of the comms branch>
```
Per-episode data, training logs and full summaries stay in the source folder on `comms`.
