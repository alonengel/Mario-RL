# 2026-11-19_smoke-run

| Field | Value |
|---|---|
| Stage | `stage-1-baseline` |
| Author | Baruh (agent) |
| Date | 2026-11-19 |
| Git commit | `63d3b5866c20d18b089a74871b646ffeefa3c8cb` (HEAD of `baruh/stages-0-1` at the time). The `baseline_ddqn` files were **not committed yet**; they landed in `a1aa6c4` |
| Machine | Baruh's PC, NVIDIA GTX 1080, CUDA 12.6, torch 2.14.0+cu126, Python 3.13.13, Windows 10 (one run on the CPU) |
| Config | `config.yaml` (in this folder; the `config` block of every run's `summary.json`) |
| Seeds | 0 (smoke, rerun, CPU, fast layers), 1 (STOP mid-run), 2 (STOP at start) |
| Total steps per run | 50 to 1,185 (see the table) |
| Wall time | 1.5 to 11.0 s per run |
| Heavy outputs | Baruh's PC, a local scratch folder (`<scratch>\runs\stage1-*\checkpoint_final.pt`, 27 MB each). Not kept long term |

This is a **pipeline check, not training**. Epsilon stayed at about 0.9999, so every action was in
practice random, and each run made at most a few hundred updates. The full write-up is
[`reports/stage-1-baseline/smoke-run-2026-11-19.md`](../../../reports/stage-1-baseline/smoke-run-2026-11-19.md).

## Command
From the repo root, with `PYTHONPATH=public\project\src` (except `stage1-stop`, which used the
node-form wrapper with no PYTHONPATH):
```
python -m baseline_ddqn.selftest
python -m baseline_ddqn.train --out <scratch>\runs\stage1-smoke --episodes 2 --max-steps-per-episode 300 --burnin 100 --seed 0
python -m baseline_ddqn.train --out <scratch>\runs\stage1-smoke-rerun --episodes 2 --max-steps-per-episode 300 --burnin 100 --seed 0
python -m baseline_ddqn.train --out <scratch>\runs\stage1-smoke-cpu --device cpu --episodes 1 --max-steps-per-episode 100 --burnin 50 --seed 0
python public/project/scripts/train_baseline_ddqn.py --out <scratch>\runs\stage1-stop --episodes 1000 --burnin 100 --seed 1
python -m baseline_ddqn.train --out <scratch>\runs\stage1-stop-mid --episodes 5 --burnin 20 --seed 2
python -m baseline_ddqn.train --out <scratch>\runs\stage1-fast --episodes 1 --max-steps-per-episode 200 --burnin 100 --seed 0 --fast-layers --fused-adam
```
`stage1-stop`: an empty `STOP` file was created after about 12 s. `stage1-stop-mid`: `STOP`
already existed at the start.

## Question
Does the stage-1 port (env + wrappers, replay buffer, Double-DQN update, logging, checkpoint,
STOP handling) run end to end on our stack, and does it follow the listener script rules?

## Results
| Run (subfolder) | Device | Steps | Updates | Episodes | Status / stop reason | Wall time | Steps/s |
|---|---|---|---|---|---|---|---|
| `stage1-smoke` | GTX 1080 | 413 | 104 | 2 | finished / episodes_done | 4.54 s | 91.1 |
| `stage1-smoke-rerun` | GTX 1080 | 413 | 104 | 2 | finished / episodes_done | 4.34 s | 95.2 |
| `stage1-smoke-cpu` | CPU | 100 | 17 | 1 | finished / episodes_done | 1.71 s | 58.6 |
| `stage1-stop` | GTX 1080 | 1,185 | 362 | 5 | stopped / stop_file | 11.04 s | 107.4 |
| `stage1-stop-mid` | GTX 1080 | 50 | 6 | 1 (partial, `end_reason = stop_file`) | stopped / stop_file | 1.54 s | 32.5 |
| `stage1-fast` (`--fast-layers --fused-adam`) | GTX 1080 | 200 | 33 | 1 | finished / episodes_done | 2.68 s | 74.6 |

- Every run exited with code 0 and wrote `metrics.csv` + `summary.json` (+ the checkpoint) under
  `--out` only. `mean_loss` and `mean_q` are filled for every episode that had updates.
- `stage1-smoke` and `stage1-smoke-rerun` give the same `metrics.csv` in every column except
  `wall_time`.
- The self-test passed: `--fast-layers` gives the same outputs as the standard CNN (max |diff|
  about 1e-8 on cpu and on the GPU), and the replay buffer rebuilds `next_state` exactly.
- Returns and `max_x` here come from random play and say nothing about learning.

Each subfolder holds that run's `metrics.csv` and `summary.json`, copied from the scratch folder.
The only edit: `output_dir` in each `summary.json` was shortened to `<scratch>\runs\...` (it held a
machine-specific temp path).

## Notes
- The code was uncommitted when these ran, so the recorded commit does not contain it. The
  pilot and the baselines (same day) ran on `a1aa6c4`, which does.
- Steps/s here include start-up (CUDA init, ROM load); not a throughput benchmark.
- `--fast-layers` still needs a check on ROCm (Alon's RX 7900 XTX).
