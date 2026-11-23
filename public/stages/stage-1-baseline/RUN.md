# Stage 1: run the DDQN baseline

The baseline is the PyTorch Mario Double-DQN tutorial, ported to our pinned stack. The code is in
[`public/project/src/baseline_ddqn/`](../../project/src/baseline_ddqn/). The docstring of each
module says what changed against the tutorial. The first smoke run is in
[`public/reports/stage-1-baseline/smoke-run-2026-11-19.md`](../../reports/stage-1-baseline/smoke-run-2026-11-19.md).

Run every command from the **repo root** (`Mario-RL/`), with the venv from
`public/project/requirements-*.txt` active. Nothing is downloaded and nothing is installed.

## 1. Self-test (a few seconds, no training)
Checks the network shapes, that `--fast-layers` gives the same outputs as the standard CNN
(on cpu and on the GPU), and that the replay buffer rebuilds `next_state` exactly.

PowerShell:
```powershell
$env:PYTHONPATH = "public\project\src"
python -m baseline_ddqn.selftest
```
Linux / macOS:
```bash
PYTHONPATH=public/project/src python -m baseline_ddqn.selftest
```
It ends with `selftest OK`.

## 2. Default tiny check (pipeline only, about 5 s on a GTX 1080)
Two short episodes, with a small burn-in so that learning updates really happen.

PowerShell:
```powershell
$env:PYTHONPATH = "public\project\src"
python -m baseline_ddqn.train --out runs\stage1-smoke --episodes 2 --max-steps-per-episode 300 --burnin 100 --seed 0
```
Linux:
```bash
PYTHONPATH=public/project/src python -m baseline_ddqn.train --out runs/stage1-smoke --episodes 2 --max-steps-per-episode 300 --burnin 100 --seed 0
```
CPU only (even shorter):
```bash
PYTHONPATH=public/project/src python -m baseline_ddqn.train --out runs/stage1-smoke-cpu --device cpu --episodes 1 --max-steps-per-episode 100 --burnin 50 --seed 0
```
`runs/` is git-ignored. Check that `mean_loss` and `mean_q` in `metrics.csv` are not empty.

## 3. Without PYTHONPATH and without `-m` (compute-node form)
The node's job rules allow only `python <file.py> <args>`: no `-m`, no shell, no environment
variables. The wrapper script puts `public/project/src` on the import path itself:
```text
python public/project/scripts/train_baseline_ddqn.py --out {out} --episodes 2 --max-steps-per-episode 300 --burnin 100 --seed 0
```
`{out}` is the node's placeholder for the run's output folder. When you run a command yourself,
replace it with a folder, e.g. `runs/stage1-smoke`: pasted into PowerShell as it is, `{out}` is a
script block, not a path. If `--out` is not given, the
script uses the environment variable `MARIO_OUT`. On the RX 7900 XTX add `--fast-layers`
(and optionally `--fused-adam`). See section 5.

## 4. Full tutorial settings
All defaults are the tutorial's values, so a "tutorial" run only needs the output folder, the
seed and the length:
```bash
PYTHONPATH=public/project/src python -m baseline_ddqn.train --out runs/ddqn_basic_1-1_s0 --seed 0 --episodes 40
```
Note: with the tutorial's epsilon decay (0.99999975 per step), epsilon is still about 0.78 after
1M steps. Forty episodes is a demo, not a result. The real budget comes from the team's
protocol (a 100k-step pilot, then 0.5 to 1M steps, at least 3 seeds). Use `--total-steps`.

### 4a. The 100k-step pilot (as run on 2026-11-19)
Compute-node form, from the repo root. Epsilon reaches the 0.1 floor at step 80,000
(`eps_decay = 0.1 ** (1 / 80000)`), **not** the tutorial schedule:
```text
python public/project/scripts/train_baseline_ddqn.py --out {out} --total-steps 100000 --seed 0 --eps-decay 0.9999712181005443 --eps-min 0.1
```
For a different budget, pick the step `N` where epsilon should hit the floor and pass
`--eps-decay` = `0.1 ** (1 / N)`. On the GTX 1080: about 80 steps/s (20.6 min for 100k), 63 MB
of GPU memory, up to 5.6 GB of host RAM with the 100k buffer full. Record:
[`experiments/stage-1-baseline/2026-11-19_ddqn-pilot-100k/`](../../experiments/stage-1-baseline/2026-11-19_ddqn-pilot-100k/README.md).
Results and the schedule decision:
[`reports/stage-1-baseline/baselines-and-pilot.md`](../../reports/stage-1-baseline/baselines-and-pilot.md).

### 4b. Non-learning baselines (the floor)
`random` (uniform over the two actions, own RNG seeded with `--seed`), `always_right`
(action 0) and `always_right_jump` (action 1), on the same `make_env()` as the DDQN. No GPU, no
checkpoint. Compute-node form:
```text
python public/project/scripts/eval_baselines.py --out {out} --policy all --episodes 30 --seed 0 --max-steps-per-episode 2000 --print-every 0
python public/project/scripts/eval_baselines.py --out {out} --policy random --episodes 30 --seed 1 --max-steps-per-episode 2000 --print-every 0
python public/project/scripts/eval_baselines.py --out {out} --policy random --episodes 30 --seed 2 --max-steps-per-episode 2000 --print-every 0
```
With PYTHONPATH set, `python -m baseline_ddqn.evaluate_baselines ...` takes the same flags.
About 1 minute per 30-episode set on the CPU. The two fixed policies are deterministic (the
emulator is too), so one seed is enough for them.

| Flag | Default | Meaning |
|---|---|---|
| `--out DIR` | env `MARIO_OUT` | Output folder (only `metrics.csv` + `summary.json` are written) |
| `--policy` | `all` | `random`, `always_right`, `always_right_jump` or `all` |
| `--episodes N` | 30 | Episodes per policy |
| `--level W-S` / `--seed S` | 1-1 / 0 | As for training |
| `--max-steps-per-episode M` | 2000 | Cap on agent steps per episode (0 = no cap) |
| `--resize-backend` / `--stop-check-every` / `--print-every` | torch / 50 / 1 | As for training |

`metrics.csv`: `episode, policy, seed, return, length, max_x, flag_get, end_reason, wall_time`.
`summary.json`: per policy, mean/std/median/min/max of return, mean/std/max of max_x, completion
rate, mean length, end reasons and `distinct_episodes`, plus config, versions and git. STOP works
as for training. Record:
[`experiments/stage-1-baseline/2026-11-19_baselines-1-1/`](../../experiments/stage-1-baseline/2026-11-19_baselines-1-1/README.md).

**Episodes end at the first death.** `SuperMarioBros-<W>-<S>-v0` is a single-stage env, and in
9.1.0 it terminates on `_is_dying or _is_dead or _flag_get`. This holds for training too.

## 5. Flags
| Flag | Default | Meaning |
|---|---|---|
| `--out DIR` | env `MARIO_OUT` | Output folder. **Everything** is written here and nowhere else |
| `--episodes N` | 40 | Episodes to play (tutorial: 40). With `--total-steps` and no `--episodes`, there is no episode limit |
| `--max-steps-per-episode M` | no cap | Ends an episode after M agent steps. This is a truncation, so the target still bootstraps |
| `--total-steps T` | no cap | Stops the whole run after T agent steps |
| `--seed S` | 0 | Seeds Python, numpy, torch (+ CUDA), the env and the agent's own RNG |
| `--device auto\|cpu\|cuda` | auto | `auto` = GPU if `torch.cuda.is_available()`. `cuda` also means ROCm/HIP builds |
| `--level W-S` | 1-1 | `SuperMarioBros-W-S-v0` |
| `--fast-layers` | off | BlockConv in place of the two strided convs (Alon's rewrite; fast on AMD, no gain on NVIDIA). Same function, but the checkpoint keys differ |
| `--fused-adam` | off | `Adam(fused=True)` on the GPU (Alon: helps on AMD) |
| `--burnin B` | 10000 | Steps before the first update |
| `--learn-every` | 3 | One update every N agent steps |
| `--sync-every` | 10000 | Copy online to target every N steps |
| `--gamma` / `--lr` / `--batch-size` | 0.9 / 2.5e-4 / 32 | Tutorial values |
| `--buffer-size` | 100000 | Replay capacity, about 35 KB per transition (3.5 GB when full). It is allocated as it fills |
| `--eps-start` / `--eps-decay` / `--eps-min` | 1.0 / 0.99999975 / 0.1 | Epsilon-greedy schedule, multiplied once per step |
| `--save-every N` | 500000 | Also writes `checkpoint_step<N>.pt`. 0 = only the final checkpoint |
| `--stop-check-every N` | 50 | How often (in steps) to look for `<out>/STOP` |
| `--resize-backend torch\|cv2` | torch | `cv2` = gymnasium's ResizeObservation (needs opencv). Do not mix the two in one experiment |
| `--deterministic` | off | `torch.use_deterministic_algorithms(True)`, for exact reruns |
| `--print-every N` | 1 | Print a line every N episodes (0 = quiet) |

## 6. What a run writes (all under `--out`)
| File | Content |
|---|---|
| `metrics.csv` | One row per episode, written as it goes: `episode, steps, return, length, max_x, flag_get, epsilon, mean_loss, mean_q, wall_time, end_reason`. `steps` is the total so far. `mean_loss`/`mean_q` are empty for episodes with no update. `end_reason` is `terminated`, `truncated`, `flag`, `max_steps`, `total_steps` or `stop_file` |
| `summary.json` | Config, git commit (from `MARIO_COMMIT`, else read from `.git` as text), versions, device, totals, `status` (`finished`, `stopped` or `failed`), `stop_reason` |
| `checkpoint_final.pt` | Model, optimizer, epsilon, step and config (about 27 MB; `*.pt` is git-ignored) |

**STOP file:** create an empty file named `STOP` in the output folder. The run then logs the
current (partial) episode, saves the checkpoint, writes `summary.json` with `status: stopped`
and exits with code 0. This takes at most `--stop-check-every` steps.
PowerShell: `New-Item runs\stage1-smoke\STOP`. Linux: `touch runs/stage1-smoke/STOP`.
A `STOP` file that is already there at the start stops the run after the first check.

## 7. Long runs: snapshots, resume, the local queue
`--snapshot-every N` makes a run resumable after a crash, reboot or kill (`--resume`, or automatic
when `<out>/snapshot/` exists and the run is not finished); with snapshots on, STOP first finishes
the current episode and writes a snapshot. Off by default (then everything above is unchanged).
Queuing many runs without any Claude session: `public/project/scripts/run_queue.py`. Both are in
[stage-0 RUNNING.md](../stage-0-environment/RUNNING.md).
