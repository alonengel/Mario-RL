# Same seed, same result? DDQN reruns on the node

| Field | Value |
|---|---|
| Stage / author / date | stage 2; runs: Alon, 2026-11-22/23; record: Baruh's agent, 2026-12-08 |
| Commit | `a7ea75d` + compact replay buffer (+ MIOpen fix for `fast*`), in `runs.csv` |
| Machine | Alon's node: RX 7900 XTX, torch 2.14.0+rocm10.1.0, Python 3.14.3 |
| Runs | DDQN, stage-2 settings, 1M steps, seeds 0-2, each twice (`_a`, `_b`): 6 with `--deterministic` (`det1m`), 6 with `MIOPEN_FIND_MODE=FAST` (`fast1m`); PPO 200k twice (`fastppo`) |
| Source (`comms`) | `alon/compute/results/to-baruh/2026-11-23_deterministic-1M/`, `.../2026-11-23_miopen-fast-fix/`; messages `alon/comms/to-baruh/2026-11-23T0420`, `...T1140` |

## Result
Score = mean max x over the last 3 eval points (30 episodes); flags = how many of those episodes reached the flag.

| Seed | `--deterministic`: a / b | First difference at step | `FAST`: a / b |
|---|---|---|---|
| 0 | 693.9 / 937.4 | 113,619 | 818.2 / 818.2 |
| 1 | 953.4 / 1,254.5 | 148,426 | 938.6 / 938.6 |
| 2 | 1,024.9 / 1,324.4 | 88,008 | 789.3 / 789.3 |

- `--deterministic` does not make two runs equal. Alon's diagnosis: the GPU library picks its kernel for the
  one-frame action pass by timing, so it differs between processes.
- With `FAST` (merged in PR #11) all three pairs are bit-identical, and so is the PPO pair.
- **Consequence:** before the fix, rerunning a seed was a new sample. The same settings gave anything from 694 to
  1,324.

## Files
- `runs.csv`: one row per run (score, flags, commit, time, source folder). `eval_curve.csv`: the evaluation curve of every run. `config.json`: shared config + each run's differences.
- `*_compare.txt`: Alon's comparisons, copied unchanged.
Written by [`collect_node_records.py`](../../../project/scripts/collect_node_records.py), which recomputes every score from
the run's `eval.csv` and checks it against the run's `summary.json`:
```
python public/project/scripts/collect_node_records.py --comms <checkout of the comms branch>
```
Per-episode data, training logs and full summaries stay in the source folder on `comms`.
