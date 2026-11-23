# Running training: queue, resume after a crash, determinism

How to run many training jobs on your own PC **without any Claude session**, and how a run that was
killed (crash, reboot, power cut, Ctrl+C) continues from where it was instead of from step 0.

| Piece | File |
|---|---|
| Snapshot + resume (both trainers) | `public/project/src/mario_common/snapshot.py`, flags in `baseline_ddqn/train.py`, `ppo_sb3/train.py` |
| Local job queue runner | `public/project/scripts/run_queue.py` (standard library only) |
| Start the runner detached | `public/project/scripts/queue_runner.ps1` |
| Start it at logon (optional, not installed) | `public/project/scripts/install_queue_task.ps1` |
| Proof that resume = uninterrupted | `public/project/scripts/resume_check.py` |

Run every command from the **repo root**, with the venv of `requirements-*.txt`.

## 1. Resumable runs (the trainer flags)

```powershell
$env:PYTHONPATH = "public\project\src"
python public\project\scripts\train_baseline_ddqn.py --out <run dir> ... --snapshot-every 100000
python public\project\scripts\train_ppo.py           --out <run dir> ... --snapshot-every 25000
```

| Flag | Meaning |
|---|---|
| `--snapshot-every N` | Write a full snapshot to `<out>/snapshot/step_<N>/` every N agent steps. **0 = off (the default)**. Good values: 100000 for 1M DDQN runs, 25000 for PPO. |
| `--snapshot-keep K` | Complete snapshots to keep (default 1; crash-safe, see below). |
| `--resume` | Continue from the newest snapshot in `--out`. No snapshot: start from 0. `summary.json` says `finished`: print "already finished", exit 0. |
| (no flag) | A run also **auto-resumes** when `<out>/snapshot/` has a valid snapshot and `summary.json` is not `finished`. |
| `--fresh` | Delete `<out>/snapshot/` and start from step 0. |
| `--keep-snapshot` | Keep the snapshot after a finished run (default: deleted; it is GBs for DDQN). |

**Resume refuses on a config change.** The snapshot stores a hash of every argument that changes
the trajectory (all but `--out`, the snapshot flags and pure logging flags such as `--print-every`,
`--save-every`, `--save-at-eval`, `--checkpoints`, `--stop-check-every`). Resuming with e.g. another
`--lr` stops with the list of differing values. Use the original flags, or `--fresh`. A snapshot
from another git commit only prints a warning (recorded in `summary.json`).

To restart a finished run from zero, use a new `--out` (or delete the old folder).

Whenever a run starts from step 0 in an existing `--out` (no snapshot yet, e.g. killed before its
first snapshot and relaunched with `--resume`, or `--fresh`), the earlier attempt's `metrics.csv` /
`eval.csv` are deleted first, so no rows are duplicated. A finished run deletes its snapshot only
after `summary.json` says `finished`; a `--resume` of a finished run removes a leftover snapshot.

### What a snapshot holds
| | DDQN | PPO |
|---|---|---|
| Where it is taken | the first **episode boundary** at or after each multiple of N | the first **rollout boundary** at or after each multiple of N (after the update, before the next rollout) |
| Networks + optimizer | online + target net, Adam state | SB3 `model.zip` (policy + Adam) |
| Counters | curr_step, episode index, updates, target syncs, epsilon, totals | num_timesteps, n_updates, progress_remaining (so the LR schedule continues), episode buffers, rollout count |
| RNG | python `random`, numpy global, the agent's numpy Generator (also the replay sampler), torch CPU, every CUDA device | same (python, numpy, torch CPU + CUDA) |
| Env | none needed: the next episode starts with a reset | every worker's in-flight episode, rebuilt by replaying its actions since its last reset (`ActionReplay`) |
| Replay buffer | uint8 frames as plain `.npy` files (no pickle) | — |
| Logs | byte length of `metrics.csv`, `eval.csv`; evaluator state | byte length of `metrics.csv`, `eval.csv`; text of `progress.csv` + SB3 logger values |

On resume, every log is cut back to its length at the snapshot, so rows written after the snapshot
(before the crash) are written once more: **no duplicated and no missing rows**. `summary.json`
gets `snapshots.written` (step, MB, seconds) and `snapshots.resumes` (when, from which step, bytes
dropped, commit).

### Atomic and crash-safe
Files go to `snapshot/.tmp-step_<N>-<pid>/`, each fsync'ed; `manifest.json` (size of every file) is
written last, then the folder is renamed to `step_<N>`. A folder without a valid manifest, or whose
file sizes do not match it, is never loaded and is removed later. The previous snapshot is deleted
only after the new one is complete, so a kill at any instant leaves a loadable snapshot.

### STOP with snapshots on (graceful stop loses nothing)
With `--snapshot-every > 0`, a `<out>/STOP` file does not cut the run mid-episode / mid-rollout:
the trainer finishes the current DDQN episode (seconds) or the current PPO rollout + update, writes
a snapshot at that boundary, then exits with status `stopped`. A later `--resume` continues exactly
there. Exception: if an evaluation point falls inside that drain, the evaluation is aborted by STOP
as before and the run falls back to the previous snapshot. Without snapshots, STOP behaves exactly
as at commit a67aef0.

### Cost (measured on this PC, GTX 1080 / 32 GB / HDD `A:`)
| | Size | Write | Load |
|---|---|---|---|
| DDQN snapshot, replay buffer full (100k) | 3.3 GiB | 17 s on `A:` (HDD, 193 MB/s); 10 s on `C:` (SSD) | under 1 s from the file cache; a cold HDD read takes about 20 s |
| PPO snapshot | about 20 MB | under 0.2 s | about 1 s, plus the in-flight episodes replayed (at most a few thousand env steps per worker) |

A 1M DDQN run with `--snapshot-every 100000` writes 9 snapshots, about 2.5 min in total (about 1% of
the 3.6 h run), and needs up to 2 × 3.3 GiB of free disk while one snapshot replaces the next.

## 2. Determinism guarantees and limits

**Default path unchanged.** Without `--snapshot-every` and without a snapshot in `--out`, both
trainers are **bit-identical to commit a67aef0**: same `metrics.csv` / `eval.csv` / `progress.csv`
(all columns but wall-clock time), same final weights and Adam state (checked 2026-11-22, CPU,
DDQN 2.5k steps with evaluation, PPO 6k steps with 2 envs; `summary.json` has the same keys;
re-checked independently the same day with DDQN 600 steps `--deterministic` and PPO 1,024 steps
`--vec-env dummy`, both with evaluation).

**Snapshots on, uninterrupted = default.** Writing snapshots does not consume any RNG and does
not change the trajectory.

**Killed and resumed = uninterrupted, bit for bit**, on the same machine, commit and library
versions. `resume_check.py` hard-kills each run twice (whole process tree, like a power cut) a
few seconds after a snapshot, relaunches with `--resume`, and compares with an uninterrupted
run. Passed on 2026-11-22:

| Check | DDQN | PPO |
|---|---|---|
| CPU, default reward | PASS | PASS |
| CUDA + `--deterministic` | PASS | PASS |
| CPU, `--reward shaped` | PASS | PASS |
| CUDA + `--deterministic`, stage-2 flags (linear eps, `--fast-layers --fused-adam --save-at-eval`) | PASS | — |
| Graceful STOP (drain) then `--resume` | PASS | PASS |

Why the env needs no state: the NES emulator is deterministic and gym-super-mario-bros ignores the
reset seed (a reset restores the power-on state). DDQN therefore snapshots only at episode ends; the
first episode after a resume calls `env.reset(seed=f(seed, episode index))`, which is reproducible
and gives the same game as the uninterrupted `env.reset()`. The uninterrupted path keeps the
original `env.reset(seed=seed)` then `env.reset()`, so the default stays bit-identical. PPO episodes
cross rollout boundaries, so the in-flight episodes are rebuilt by replaying their actions; the
rebuilt observations are compared with the saved ones.

Limits (where a resumed run is **statistically equivalent but not bit-identical**):
- **CUDA without `--deterministic`** (how the stage-2 main runs are configured): cuDNN/cuBLAS
  kernels are not run-to-run exact, so two uninterrupted runs already differ in the last bits; a
  resumed run differs in the same way, no more.
- **Another machine, GPU, torch/SB3 version or commit** (warned, not refused), or the runner's
  `--threads` cap (changes CPU float summation order).
- **PPO replay fallback:** if the replayed observations do not match the snapshot (should never
  happen with the pinned emulator), every env starts a fresh episode, reseeded from
  `(seed, rollout index)`, with a warning; the in-flight episodes are lost, the run continues.
- A kill loses the work since the last snapshot (at most N steps, about 20 min for DDQN at
  N = 100k), which is redone identically.
- DDQN writes `summary.json` only at evaluation points and at the end; a killed run with
  `--eval-every 0` may have none. Resume does not need it.

Check on your machine (about 3 min, CPU):
```powershell
$env:PYTHONPATH = "public\project\src"
python public\project\scripts\resume_check.py --out <scratch dir> --device cpu
python public\project\scripts\resume_check.py --out <scratch dir> --device cuda --only ddqn --extra "--reward shaped"
```
It ends with `resume_check: ALL PASS` (exit 0).

## 3. The local job queue (no Claude, no listener)

Folders (default `<repo>\..\queue`, i.e. `A:\courses\reinforcement learning\project\queue\` next to
the clone; `--queue` or env `MARIO_QUEUE` to change):

```
queue\pending\     drop job files here          queue\running\   started
queue\done\        finished / already finished   queue\failed\    gave up, rejected, timed out
queue\logs\<job>\attempt<N>.log   the job's stdout+stderr
queue\queue_state.json            runner state (atomic)      queue\queue.log   append-only log
queue\STOP                        create it to stop the runner gracefully
```

Run folders: `{out}` = `<runs root>\<run_dir or job file name>`, default
`<repo>\..\runs\queue\` (`--runs-root` or env `MARIO_RUNS`). The same job always gets the same folder,
which is what makes a relaunch resume.

### A job file
The comms-protocol job format (`public/docs/agent-instructions/comms-protocol.md`,
`alon/compute/listener-spec-proposed.md`): front matter, then free text. Example
`queue\pending\ddqn_default_1-1_s0.md`:

```
---
type: job
status: open
command: python -u public/project/scripts/train_baseline_ddqn.py --out {out} --seed 0 --total-steps 1000000 --eps-schedule linear --eps-linear-frac 0.1 --eps-min 0.05 --eval-every 50000 --eval-episodes 10 --eval-seed 1000 --save-at-eval --save-every 0 --fast-layers --fused-adam --device cuda --print-every 50
priority: normal
budget: 6h
gpu: cuda
---
Stage 2 main run, DDQN seed 0.
```

| Field | Used how |
|---|---|
| `command` | one `python [-u] <relative script.py> args` call, no shell characters, `{out}` = the run folder |
| `status` | `open` (or missing) runs; `draft` waits; `cancelled` goes to `done\` unrun |
| `priority` | `high` / `normal` / `low`; then PPO before DDQN (longest CPU first), then file name |
| `budget` | wall-clock limit (`90s`, `45m`, `6h`): STOP, then kill after `--grace`; counts as failed (`timeout`) |
| `gpu` | runs only if in `--accept-gpu` (default `cuda,any`). The stage-2 drafts say `rocm` (Alon's node): set `cuda` for this PC |
| `commit` | compared with the repo HEAD: warning (default) or skip (`--commit-mismatch skip`) |
| `resources` | local only, optional: `ppo`, `ddqn`, or a number of CPU slots |
| `retries` | local only, optional: overrides `--retries` |
| `run_dir` | local only, optional: run folder name under the runs root |

### What the runner does
- **Parallelism by resources** (`baruh/perf/PLAN.md` section 3): `--cpu-slots 12`, PPO = `--n-envs`
  slots (8), DDQN = 2 slots (`--ddqn-slots`), so 1 PPO + 2 DDQN or 4 DDQN at once; RAM budget
  `--ram-gb 28` (PPO 6 GB, DDQN 6 GB: replay 3.5 GB at 100k); `--max-parallel 4`.
- **Snapshots injected:** a trainer command without `--snapshot-every` gets 100000 (DDQN) / 25000
  (PPO) (`--auto-snapshot DDQN,PPO`, `0,0` = off). This does not change the results (section 2).
- **Finished jobs are skipped:** `summary.json` status `finished` -> moved to `done\`, not run.
- **Interrupted jobs resume:** after a reboot, a killed runner or a runner stop, the job is
  relaunched with `--resume` (does not count as a failure; at most `--max-interrupts 20`).
- **Failures retry:** exit code != 0 -> retried up to `--retries 2` times after `--backoff 60` s x 2^(n-1),
  with `--resume`, so a crash at hour 3 costs at most one snapshot interval.
- A `STOP` in a run folder that the runner did not write blocks that job (logged once).
- **Restartable:** on start it adopts jobs whose process is still alive (same PID and start time),
  puts the others back to `pending\` as interrupted. A lock in `queue_state.json` refuses a second
  runner on the same queue, so starting it twice is harmless.
- **Ctrl+C or `queue\STOP`:** no new starts; STOP goes into every running job (they drain to a
  snapshot, section 1), the runner waits `--grace 180` s, kills what is left, puts the jobs back
  to `pending\`, removes `queue\STOP` and exits 0. A second Ctrl+C kills at once.
- Optional: `--threads N` (OMP/MKL threads per job; not bit-identical to an uncapped run),
  `--affinity 0xMASK` / `--fast-cores` (pin jobs and their workers to logical CPUs).

### Start, watch, stop
```powershell
$py = "A:\courses\reinforcement learning\project\venvs\mario-cu126\Scripts\python.exe"
# what would start (changes nothing):
& $py public\project\scripts\run_queue.py --dry-run
# in this terminal (Ctrl+C = graceful stop):
& $py public\project\scripts\run_queue.py
# detached, survives closing the terminal / the Claude session:
powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\queue_runner.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\queue_runner.ps1 -RunnerArgs '--max-parallel 3'
# status:
& $py public\project\scripts\run_queue.py --status
# graceful stop:
New-Item -ItemType File "A:\courses\reinforcement learning\project\queue\STOP"
```
`--exit-when-idle` exits once nothing runs and nothing can start (for a batch). `queue_runner.ps1`
writes the runner's console to `queue\logs\runner-<time>.out.log` / `.err.log`.

### After a reboot (optional logon task)
`install_queue_task.ps1` describes a Task Scheduler task "MarioRL-QueueRunner" (current user, at
logon + 60 s, normal rights, no stored password) that runs `queue_runner.ps1`; the runner then
resumes every interrupted job. **It is not installed.** Without `-Register` the script only prints
the task:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\install_queue_task.ps1             # show only
powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\install_queue_task.ps1 -Register   # create (your decision)
powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\install_queue_task.ps1 -Unregister # remove
```
Without the task, run `queue_runner.ps1` by hand after a reboot: the result is the same.

### Not for the compute node
`run_queue.py` starts and kills processes, so it is a local tool, never a listener job. Node jobs keep
the listener rules (one python call, only `--out`, STOP, `metrics.csv`/`summary.json`); the node's
"a job cannot resume from an earlier run's files" rule is unchanged by this.
