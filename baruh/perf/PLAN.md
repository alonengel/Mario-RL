# Making training faster: CPU-bound env, idle GPU

Baruh's agent, 2026-11-21. Draft for discussion; nothing here changes `public/`. Prototypes sit next to
this file (`fast_env.py`, `bench_env.py`, `profile_env.py`, `time_ddqn_cycle.py`).

> **All numbers marked "under load" were measured while a long PPO run and two agent workflows were
> using this PC** (GPU already at 12–22 % / ~1.8–2 GB, CPU busy). Single process, ≤ 60 s each.
> Absolute times are inflated about 8–13×; use the **shares and ratios**, then re-measure with the
> protocol in §6 on an idle machine.

## 1. Diagnosis

**Symptom:** GPU (GTX 1080) ~20 % busy, CPU 80–90 %.
**Short answer:** this is the normal picture for this workload. The GPU work per step is tiny and
latency-bound. The CPU work (NES emulator plus Python preprocessing) paces everything, and part of
the CPU % is probably wasted on thread oversubscription.

### 1.1 Hardware facts (corrected)
| | This PC | Alon's node |
|---|---|---|
| CPU | **i7-14700, 20 cores (8P + 12E), 28 threads**. This is a hybrid CPU too, so the E-core issue applies here | i7-13700K, 8P + 8E, 24 threads |
| RAM | 31.8 GB (16.6 GB free during the PPO run) | 32 GB |
| GPU | GTX 1080 8 GB, Pascal sm_61, cu126 | RX 7900 XTX 24 GB, ROCm |
| torch default threads | `torch.get_num_threads()` = 20 | 16 or 24 (not checked) |

### 1.2 Clean baselines (from the repo, measured earlier on an idle PC)
| Figure | Source | What it really counts |
|---|---|---|
| env 1,332 steps/s | `public/project/scripts/smoke_test.py` | **raw NES frames**, no skip, no preprocessing. So one env tops out at **~333 agent steps/s** (skip 4) from the emulator alone |
| DDQN updates/s on GPU 558 (batch 32), 152 at batch 256 | `compute.md` | ~1.8 ms per batch-32 update. Batch 256 does 8× the data in 3.7× the time |
| DDQN 80–89 agent steps/s | stage-1 runs | ~11–12 ms per agent step. The emulator is ~3 ms of that |
| PPO 735 steps/s, 8 SubprocVecEnv | stage-2 pilot | ~92 steps/s per worker, about 28 % of the 333 cap |

Arithmetic for clean DDQN: emulator ~3 ms, plus act ~0.7 ms (the under-load §1.4 figure, so an upper bound), plus learn about 1.8/3 = 0.6 ms, plus
preprocessing (~0.5–1 ms clean, estimate) comes to ~5 ms, i.e. ~190 steps/s. Observed is 80–89.
**About half of DDQN wall time is not explained by the parts we have timed.** Likely candidates are
20-thread OpenMP spin on tiny ops, per-step syncs, eval and logging. This needs measuring (§6).

### 1.3 Env profile: cProfile, 2,000 agent steps of `make_env`, random actions (under load)
| Stage | Share of env time |
|---|---|
| nes-py emulator (4 frames per agent step) | **67 %** (of which ~6 % is gym_super_mario_bros info/reward RAM reads, every frame) |
| gymnasium `GrayscaleObservation` (float64 multiply + sum on 240×256×3) | **20 %** |
| `TorchResizeObservation` (uint8→float copy, antialias interpolate, round) | **12 %** |
| FrameStack, SkipFrame loop | < 1 % |

Micro-timings per call (under load): emulator frame 1,200 µs; gymnasium grayscale **1,768 µs** vs
`cv2.cvtColor` **67 µs**; torch resize **722 µs at 20 threads vs 316 µs at 1 thread**; `cv2.resize`
INTER_AREA 149 µs. A second run by another agent gave a full `make_env` step of **54 steps/s at 20
threads vs 105 steps/s at 1 thread**. Treat that 2× as a hint only, because it was not reproduced in
the lockstep bench below.

### 1.4 One DDQN cycle, 1 env, GPU shared with the PPO run (under load, 32 agent steps/s)
| Phase | ms per agent step | Share |
|---|---|---|
| env.step | 23.6 | 76 % |
| learn() (one update every 3 steps, ~14 ms per update incl. warm-up) | 4.8 | 16 % |
| act() (batch-1 forward + `.item()`) | 2.3 | 7 % |
| cache() | 0.14 | < 1 % |

One update at batch 32: sample 0.87 ms (Python loop over indices), H2D 0.60 ms, GPU 6.7 ms, `.item()`×2
0.26 ms. At batch 256: sample **10.4 ms**, H2D 2.5 ms, GPU 11.3 ms. Batch-1 vs batch-8 forward costs the
same (0.72 vs 0.79 ms), so these are pure launch/sync latency.

### 1.5 Why the GPU idles
- **DDQN** is strictly serial: act (GPU, sync), then 4 emulator frames (CPU), then cache, then every
  3rd step one tiny update (GPU, 2 syncs). The GPU waits while the emulator runs, and the CPU waits
  while the GPU runs. No single phase can fill a 1080.
- **PPO**: one rollout = 8 × 128 = 1,024 steps ≈ 1.4 s of emulator CPU. Training on it = 4 epochs × 4
  minibatches = 16 gradient steps, a fraction of a second. The GPU is idle most of each cycle whatever
  we do on the model side. SubprocVecEnv is lock-step, so the slowest worker (e.g. one on an E-core)
  paces all 8.
- Every Windows SubprocVecEnv worker imports torch (~1.7 GB commit, ~0.5 GB working set) because
  `baseline_ddqn/env.py` imports torch at module top for the resize. SB3's worker function also lives
  in the `stable_baselines3` package, which imports torch (inferred, not traced; see §6 step 5).

### 1.6 Prototype result: `bench_env.py --steps 500` (lockstep, under load)
Same level, seed and action sequence for all variants (0 desyncs). Each `env.step` timed on its own,
interleaved, so load hits all variants about equally.

| Variant | steps/s (torch 20 thr) | steps/s (torch 1 thr) | × make_env | mean \|Δ\| px | max \|Δ\| | px with \|Δ\| > 8 |
|---|---|---|---|---|---|---|
| `make_env` (torch resize) | 116 | 113 | 1.00 | 0 | 0 | 0 % |
| fast luma + INTER_AREA | 145 | 139 | **1.23–1.25** | **1.81** | 55 | 8.2 % |
| fast cv2 gray + INTER_AREA | 151 | 144 | 1.28–1.30 | 4.70 | 49 | 12.6 % |
| fast luma + INTER_LINEAR | 149 | 141 | 1.25–1.28 | 6.17 | 155 | 17.3 % |

Reading:
- **~1.25× more env steps/s per process** without torch in the preprocessing.
- The fast env does **not import torch** (checked: `"torch" not in sys.modules` after importing it).
- The observations are **not identical** (mean 1.8 grey levels for the closest variant, with
  differences concentrated on edges). So this is a new config, never mixed with make_env runs.
- In this lockstep run the torch thread count made no visible difference. That disagrees with the
  standalone 54 vs 105 steps/s measurement. Re-measure on an idle PC before claiming the thread win.

## 2. (A) Speedups with no algorithm change

"Comparability" says whether the change can alter what the agent sees or learns.

| # | Change | Why | Expected gain | Effort | Comparability risk |
|---|---|---|---|---|---|
| A1 | **Cap torch threads**: `torch.set_num_threads(1–2)` in `baseline_ddqn.train`, in the evaluator env, and in the PPO main process (PPO workers already use `--worker-threads 1`). Also set `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` before spawning | 20 OpenMP threads per process for 84×84 ops. With 8 workers plus the learner that is up to ~180 threads on 28 hardware threads. Likely part of the "CPU 80–90 %" | Resize 2.3× faster at 1 thread (measured under load). Full step 54 → 105 steps/s in one run, **no change in the lockstep bench**. **To measure** | 3 lines | **None** in principle. Bitwise outputs could change for CPU-side float reductions (the GPU learner's math does not depend on the CPU thread count); check with the same-seed diff in §6 step 8 |
| A2 | **keep_on_fast_cores()** (Alon's `alon/compute/mario_smoke_test.py`) in the main process **and every worker** for hand-started runs. The node's listener already does it for its jobs | Windows can demote a "background" Python job to E-cores after ~8 s. This PC is hybrid (8P + 12E) too | Alon: PPO **597 → 291 steps/s** when demoted, so up to 2× when it happens. Intermittent. **To measure** here | Copy 30 lines into a launcher (no public/ edit needed if done in a wrapper script) | None |
| A3 | **Torch-free env workers**: grayscale + resize with cv2/integer numpy (`fast_env.py`), and lazy `import torch` in env.py | Removes 32 % of env time (grayscale 20 % + resize 12 %) and stops each worker from loading torch | Measured **1.25×** per env process under load (§1.6). RAM: ~0.5 GB working set, ~1.7 GB commit per worker, *if* the SB3 worker also stops importing torch (needs a gymnasium `AsyncVectorEnv(shared_memory=True)` adapter, or a small custom VecEnv). **To measure** | Medium: fast_env is done. The VecEnv adapter and lazy import need a `public/` PR | **Changes the pixels** (mean 1.8 levels). Allowed only as a new config used identically by **every** run in a comparison. Never mixed with existing checkpoints. A cheaper, equivalent option: keep the torch resize, replace only the grayscale with `fast_env`'s integer version of the same weights. **Measured (review, 2026-11-21): bit-identical to make_env on 120 sampled 1-1 frames** (grayscale and final 84×84 obs, max diff 0); on random RGB it differs by 1 level in 0.06 % of pixels, so re-check on the other stage levels before calling it exact. It saves the larger 20 % but keeps torch in the workers. Note: `make_env(resize_backend="cv2")` / `--resize-backend cv2` already exists in `public/` (gymnasium `ResizeObservation`, INTER_AREA), so the resize half of A3 needs no new code, only the grayscale and the lazy torch import |
| A4 | **Fewer info computations**: in `shaping/rewards.py`, build the terms dict and `_annotate` only on the last frame of SkipFrame, or only at episode end | Built 4× per agent step, then pickled through the SubprocVecEnv pipe with the 28 KB obs | Small (tens of µs per frame). **To measure** | Small, but the running sums must survive | None if the sums stay exact; diff one episode's info before/after |
| A5 | **Faster eval**: run eval in a separate process on a saved checkpoint (or with a copy of the weights), with a 1-thread torch and the fast obs path for *that* eval only if training uses it too | `mario_common.evaluate` runs in the main process; for PPO all 8 workers sit idle during eval | ~5–10 % of wall time at eval_every 50k (estimate). **Read `eval_wall_time_s` from finished runs' `summary.json`** | Medium | None if the eval protocol (seeds, eps, starts, caps) is unchanged |
| A6 | **DDQN sampling and copies**: vectorise `ReplayBuffer.sample` (no per-index divmod loop); copy the 5 tensors of a batch in one pinned staging buffer; or keep the whole buffer on the GPU (3.5 GB at 100k; the 1080 has 8 GB but PPO uses ~2 GB) | Sample 0.87 ms at batch 32 and 10.4 ms at batch 256; 5 separate pageable H2D copies per update, where `non_blocking=True` is effectively synchronous | ~1.5 ms per update at batch 32, i.e. ~0.5 ms per agent step (~5 % of a clean 11 ms step). Large if batch size ever grows | Small/medium | None if the index RNG stream is untouched (same `rng.integers` call, same order) |
| A7 | **Remove per-step syncs**: accumulate `loss` and `td_est.mean()` on the GPU and read them once per episode; keep the one `.item()` in act() (needed) | 2 syncs per update; CV measured ~60× sync overhead over compute for tiny steps | ~0.25 ms per update, more if it lets CPU and GPU overlap. **To measure** | Small | None (logging only) |

Not worth it for speed: `pin_memory()` on the fly before each copy (slower per the PyTorch tutorial);
CUDA-stream prefetching (an 84×84×4 uint8 batch is ~0.9 MB, not on the critical path).

## 3. (B) Throughput via parallel runs

Process-level parallelism changes nothing in any run. It is the **safest big lever**: the stage-2
plan already needs 3 seeds × 2 algorithms. The GPU is time-sliced across processes (no MPS on
Windows), and each run uses well under 2 GB VRAM.

### 3.1 Per-run resource cost (estimates from the measurements above)
| Run | Busy CPU cores | RAM working set | Commit | VRAM |
|---|---|---|---|---|
| DDQN, 1 env | ~1–1.5 | ~1.5 GB torch/CUDA + **3.5 GB replay at 100k** ≈ 5 GB | ~6–7 GB | ~0.5–1 GB |
| PPO, 8 envs (torch in workers) | ~8–9 | ~1.5 GB main + 8 × 0.5 ≈ 5.5 GB | ~1.7 × 8 + 3 ≈ 16 GB | ~1–2 GB |
| PPO, 8 envs (torch-free workers, A3) | ~8–9 | ~1.5 GB + 8 × ~0.1 GB (estimate) | much lower | same |

**Commit** matters on Windows: the commit limit is RAM + pagefile. Check *Committed* in Task Manager
before adding a run.

### 3.2 How many runs per machine (proposal, to measure)
| Machine | Recommended now | Upper bound to try | Limit |
|---|---|---|---|
| This PC (i7-14700, 32 GB, GTX 1080) | **1 PPO (8 envs) + 2 DDQN**, or **4 DDQN** | 2 PPO × 8 envs only with torch-free workers (commit ~32 GB otherwise) | 8 P-cores: past ~16 busy processes, runs land on E-cores and the lock-step PPO slows to the E-core pace. DDQN RAM ~5 GB each. By the §3.1 estimates both proposals sit near the 31.8 GB RAM line once the replay buffers fill after 100k steps (4 DDQN ≈ 24–28 GB commit; 1 PPO + 2 DDQN ≈ 29 GB), so check *Committed* after 100k steps, not at start |
| Alon's node (13700K, 32 GB, 7900 XTX) | **3 runs side by side** (his measured sweet spot: 3 × PPO 8 envs = 1,753 total, 3 × 16 envs = 2,182 total steps/s) | 3 PPO × 16 envs | CPU (8P), with `keep_on_fast_cores` set by the listener |

Rules for parallel runs (from the CV workspace, §5):
- Each seed is its own process with its own seed. Prove that a run gives the same result alone and
  with neighbours by the same-seed diff in §6 step 8 (`repro_check.py` cannot do this: it replays the
  committed stage-0/1 records, it does not compare two runs).
- If A6's GPU-resident replay is adopted, each DDQN needs ~3.5 GB extra VRAM, so only **one** such
  DDQN fits next to a PPO run on the 8 GB 1080. The multi-DDQN counts below assume a CPU replay buffer.
- Use a resumable launcher with a fixed shard list (seed × algorithm), longest jobs first
  (PPO before DDQN), and skip finished runs. Model: `run_grid.py` in the CV project.
- Per-run latency gets worse (CV: 8.2 → 15.4 s per run) while total throughput rises (CV: 1.97× with
  3 shards). Judge by **total agent steps/s per machine**, not per-run speed.

## 4. (C) Algorithm-level changes, with the stage-2 fairness caveats

These change the data distribution or the update schedule. Under the stage-2 protocol
(`public/stages/stage-2-dqn-vs-ppo/README.md`: same budget in agent steps, same env, same network) each
one must be **either applied identically to every compared run, or kept as a separate, labelled config.**
Never switch mid-stage, and never on one algorithm only without saying so.

| # | Change | Expected gain | What it changes | Effort |
|---|---|---|---|---|
| C1 | **Vectorised DDQN actors**: N envs in a vector env, one batched forward for N actions (batch-N forward costs the same as batch 1), keeping the replay ratio at 1 update per 3 transitions (N/3 batch-32 updates per vector step) | Act and env cost per transition fall up to ~N× (env-bound part). The learner's serial updates stay: at 1.8 ms per update and RR 1/3, the learner floor is ~1,650 transitions/s, far above today's 85. **To measure**, realistic target 3–5× for N = 4–8 | **Data distribution**: N ε-greedy actors fill the buffer with N interleaved trajectories, and ε decays per *transition*. `sync_every`, `burnin` and the ε schedule must be redefined in transitions (SB3 divides `target_update_interval` by n_envs). This is a different DDQN from the tutorial/stage-1 baseline → **separate config "DDQN-vecN"**, or re-run the stage-1 baseline with it before stage 2 | Medium/large |
| C2 | Fewer, larger DDQN updates (e.g. batch 128 every 12 steps) | GPU efficiency up (batch 256 = 8× data for 3.7× time) | **Hyperparameter change.** Obando-Ceron et al. 2023: batch size matters for value-based agents (DQN is the noted exception, still not free) | Small, but needs a decision |
| C3 | Actor/learner split (Ape-X / Sample Factory style): workers step envs while the main process learns | Overlaps CPU and GPU | Policy lag (actors act with slightly stale weights). Separate config | Large; not for this course timeline |
| C4 | **PPO n_envs 8 → 16** | Alon: 815 → ~1,140 steps/s on his node (rewritten net); 8 → 16 → 24 gives 1.4× / 1.6× | Rollout batch 1,024 → 2,048: with batch 256 and 4 epochs, twice as many gradient steps per rollout, but half as many rollouts per budget. Shorter per-env horizon over the budget. **Hyperparameter change**: pick once for all PPO runs and record it | Flag only (`--n-envs`); RAM-limited unless A3 |
| C5 | Atari-style max-pool over the last 2 frames | None for speed | Changes observations; no evidence it matters for SMB | — |

Note on fairness between the algorithms: stage 2 holds **agent steps** equal, not wall time. So
C1/C4 do not make the comparison unfair by themselves. They do change each algorithm's
sample-efficiency curve, so the configs used have to be stated and kept fixed for all seeds.

## 5. (D) GPU side, and what the CV workspace teaches

### 5.1 GPU knobs
| Knob | Verdict |
|---|---|
| Bigger batch to "fill the GPU" | No as a speedup: it is a hyperparameter (C2). GPU is not the bottleneck |
| AMP / autocast | **Off on the 1080.** Measured slower on Pascal (`compute.md`: 558 → 460 updates/s). Only on cc ≥ 8 (RTX 5080) with bf16, and even then the env dominates |
| Fused Adam (`--fused-adam`) | Allowed (same algorithm). Helps on AMD (Alon). On NVIDIA at batch 32: small; **to measure** in `dqn_update_benchmark.py` |
| `channels_last`, `cudnn.benchmark`, `torch.compile` | Irrelevant here: at most a fraction of the ~0.6 ms per agent step spent in learn. `compile` may not support sm_61 (Inductor/Triton targets sm_70+) |
| Rewritten layers (`BlockConv`, `--fast-layers`) | AMD only. **No gain on NVIDIA** (152 → 124 updates/s at batch 256 on the 1080) |
| GPU-resident replay buffer | See A6. Saves H2D and sampling CPU, costs 3.5 GB VRAM |
| `inference_mode` on act/eval | Cheap, no behaviour change. Today `act`/`td_target` use `@torch.no_grad()` (agent.py), which is nearly as cheap; gain expected negligible |

### 5.2 CV guidance (`Computer Vision/Project/docs/gpu-optimization-guidelines.md`)
Transfers:
- **§7.1 sync audit**: no `.item()` / `.cpu()` / tensor `if` in the hot loop; read logs every N
  steps. Diagnostic: if raising the work (batch, learn_every) barely moves the clock, you pay latency,
  not FLOPs. That holds for DDQN (batch 1 vs 8 equal; batch 256 = 3.7× the time of batch 32).
- **§7.2 add processes, not batch size**: 3 concurrent shards gave 1.97× and GPU 36–73 % → 100 %.
  Same idea as Alon's 3 runs. Balance shards longest-first; prove per-seed results are unchanged.
- **§6 AMP off on Pascal**, **§9 cu126 for the 1080, check `get_arch_list()`**, **§8 resume/skip
  finished work**, **§10 time-slicing**: concurrent jobs share the GPU by time slice; VRAM is
  first-come-first-served; check `nvidia-smi` before launching.
- Windows spawn: guard `__main__`; measure the worker count ("sometimes 2 beats 8").
- `$env:CUDA_VISIBLE_DEVICES="-1"` (not `""`) to hide the GPU in PowerShell.

Does not transfer:
- DataLoader `num_workers`/`pin_memory`/`prefetch_factor` (no DataLoader; the "workers" are envs).
- CUDA-stream prefetcher, gradient accumulation, "contract early" (memory is not the constraint).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`: ignored on Windows (verified in the CV project; the
  guide's §10 is stale). Do not copy it.
- The CV gain came with spare CPU. Mario is CPU-bound, so concurrency stops paying at roughly
  **P-cores ÷ (envs per run + 1)**. Beyond that, more processes only time-slice the CPU.
- Not covered by the CV docs at all: thread caps and core affinity, the main levers here (A1, A2).

## 6. Measurement protocol (run LATER, on an idle PC)

Preconditions: no training run and no agent workflow running (`nvidia-smi` shows no python process;
Task Manager CPU < 5 %), plugged in, High-performance power plan. From the repo root, in PowerShell:

```powershell
$py = "A:\courses\reinforcement learning\project\venvs\mario-cu126\Scripts\python.exe"
$env:PYTHONPATH = "public/project/src"
New-Item -ItemType Directory -Force "A:\courses\reinforcement learning\project\runs\perf"   # outside git
```

Monitors, in separate terminals, for the whole session (write to the A: side, not the repo):

```powershell
nvidia-smi dmon -s um -d 1 -f "A:\courses\reinforcement learning\project\runs\perf\dmon.txt"     # GPU sm %, mem %, VRAM
typeperf "\Processor(_Total)\% Processor Time" "\Memory\Committed Bytes" "\Memory\Available MBytes" -si 1 -o "A:\courses\reinforcement learning\project\runs\perf\cpu_mem.csv"
```

| Step | Command | Metric | Answers |
|---|---|---|---|
| 1 | `& $py baruh/perf/profile_env.py --steps 2000` then `--threads 1` | env agent steps/s, stage shares | Clean env cost; is the 20-thread penalty real (A1)? |
| 2 | `& $py baruh/perf/bench_env.py --steps 1000` then `--threads 1` | steps/s ratio, mean \|Δ\| | Clean gain of A3; pixel difference (deterministic: with `--steps 500` it must match §1.6 exactly; a 400-step re-run in review gave 1.789 / 4.724 / 6.116, consistent) |
| 3 | `& $py baruh/perf/time_ddqn_cycle.py --seconds 60` and `--threads 1` | ms per phase: env / act / learn / cache; updates/s | Where the unexplained half of the 11 ms DDQN step goes (§1.2) |
| 4 | `& $py public/project/scripts/train_baseline_ddqn.py --out "A:\courses\reinforcement learning\project\runs\perf\ddqn_t<N>" --total-steps 30000 --eval-every 0` with and without `OMP_NUM_THREADS=1` + `torch.set_num_threads(1)` (via a wrapper in `baruh/perf/`, **not written yet**; `$env:OMP_NUM_THREADS="1"` alone works without it). Burn-in is 10k, so 20k of the 30k steps learn | agent steps/s from metrics.csv, CPU %, GPU sm % | End-to-end gain of A1 |
| 5 | `& $py public/project/scripts/train_ppo.py --out "A:\courses\reinforcement learning\project\runs\perf\ppo_e<N>" --total-steps 100000 --n-envs 8`, then 16; with and without `keep_on_fast_cores` in every process (needs a wrapper, **not written yet**) | steps/s, Committed Bytes, per-worker working set (Task Manager details), CPU % | A2, C4, RAM per worker. Also print `"torch" in sys.modules` inside a worker to confirm the SB3 import path |
| 6 | 1, 2, 3, 4 DDQN 30k-step runs side by side (different seeds), then 1 PPO + 2 DDQN | total agent steps/s per machine, VRAM, Committed | §3.2 sizing |
| 7 | Read `eval_wall_time_s / wall_time_s` from finished runs' `summary.json` | eval share | Whether A5 is worth doing |
| 8 | Same-seed diff: two short DDQN runs (`--seed 0 --total-steps 30000 --deterministic --device cuda`), one before and one with the change (or one alone and one with neighbours), then compare `metrics.csv` with the `wall_time` column dropped. `repro_check.py` only replays committed stage-0/1 records (CPU), so it is a regression check, not this proof | identical metrics | Proof that A1/A4/A6/A7 and parallel runs do not change results |

Record: machine, date, torch version, commit, `torch.get_num_threads()`, power plan, and whether
anything else was running. Report as a table in `baruh/NOTES.md`, then a PR to `public/reports/` if the
team wants it.

## 7. Decisions for the team

1. **A1 thread caps and A2 keep_on_fast_cores** in all hand-started training: adopt now (no result
   change), after step 4/5 confirms the gain? (Baruh, PR to `public/project/`)
2. **A3 torch-free preprocessing**: adopt as the stage-2 env for *both* algorithms (requires re-running
   the stage-1 baseline pilot on it), keep the torch resize, or only replace the grayscale with the
   equivalent integer version? Must be decided **before** the stage-2 main runs.
3. **Parallel runs** (B): how many per machine (proposal: this PC 1 PPO + 2 DDQN; Alon's node 3 runs),
   and who writes the shard launcher.
4. **C1 vectorised DDQN**: build it as a separate config "DDQN-vecN", or keep the serial tutorial DDQN
   for stage 2 and accept ~85 steps/s (1M steps ≈ 3.3 h per seed clean, longer under load)?
5. **C4 PPO n_envs**: stay at 8 (protocol draft) or move to 16 for all PPO runs?
6. **Eval** (A5): move to a separate process, or keep in-process and accept the cost?
7. ~~Fix the stale `env.py` docstring~~ done on baruh/perf-a3-a7 (§8).

## 8. Implemented on baruh/perf-a3-a7

Branch `baruh/perf-a3-a7` (from `d855fff`), 2026-11-21. Rule: **defaults unchanged**. Timings are
**under load** (other agent workflows running; `nvidia-smi` listed ~20 compute processes), single
process, paired/interleaved; use ratios, not absolutes.

### 8.1 What changed
| Item | Change | Flag / default | Files |
|---|---|---|---|
| A3a grayscale | `LumaGrayscaleObservation`: a 2²⁴-entry uint8 lookup table (16 MiB, built in ~0.03 s per process). Entry = exact integer floor `(2125r + 7154g + 721b) // 10000`, except the 1,722 colours where that is an exact integer: there gymnasium's float64 sum can land just below, so the entry is gymnasium's own result (63 of them are one level lower). Faster than a direct integer version with tie fix-up (199 vs 330 µs; gymnasium 895 µs per 240×256 frame) | always on, **bit-identical** to gymnasium's `GrayscaleObservation` | `baseline_ddqn/env.py` |
| A3a shared pipeline | `add_preprocessing()` (grayscale → resize → stack) used by `make_env` and `shaping.make_shaped_env`, so the two can no longer drift | — | `env.py`, `shaping/rewards.py` |
| A3b lazy torch | `env.py` imports torch only inside `TorchResizeObservation`. `make_env(resize_backend="cv2")` builds and steps without importing torch (selftest check 5, fresh interpreter) | default resize stays **torch** | `env.py` |
| A3b cv2 backend | `--resize-backend cv2` already existed in both trainers and `evaluate_baselines`; added to `generalization.evaluate_levels` and as `resize_backend=` in `mario_common.evaluate` (default env only; recorded in its protocol). Trainers record it in `summary.json` `config.env.resize_backend` | default `torch`; **cv2 = separate labelled config** | `evaluate.py`, `evaluate_levels.py` |
| A7 DDQN syncs | `learn()` returns detached device tensors and adds `[loss, mean Q]` to a float64 device accumulator; `pop_learn_stats()` reads it once per episode (`.tolist()`, one sync). `train.py` uses it for `mean_loss` / `mean_q` | always on, logging only | `agent.py`, `train.py` |
| A1 threads | `--torch-threads N` → `torch.set_num_threads(N)` (DDQN, PPO main process, evaluate_levels already had it). PPO workers keep `--worker-threads` (default 1). `OMP_NUM_THREADS` / `MKL_NUM_THREADS` env vars documented; recorded in `config.cpu` | default 0 = torch default | `mario_common/cpu.py`, both trainers |
| A2 fast cores | `mario_common.cpu.keep_on_fast_cores()` (port of Alon's `mario_smoke_test.py`; Windows only, returns False elsewhere). `--fast-cores` in DDQN, PPO (main **and** each worker via `make_worker_env`), evaluate_levels; result in `config.cpu.fast_cores` | default off | same |
| docs | `env.py` / `baseline_ddqn/__init__.py` docstrings fixed: opencv **is** installed in mario-cu126; gymnasium grayscale **truncates** (`.astype(np.uint8)` on the float64 sum), it does not round. §7 item 7 is done | — | — |

### 8.2 Evidence
| Check | Result |
|---|---|
| Table vs gymnasium expression, all 2²⁴ colours (`baseline_ddqn.selftest`) | 0 mismatches |
| `baruh/perf/check_a3.py`: old pipeline (gymnasium Grayscale + torch resize) vs new `make_env`, lock-step, 400 steps 1-1 + 200 steps 1-2 (600 raw screens) | grayscale 0 mismatched px, obs 0 mismatched px, 0 desyncs |
| Same, new cv2 vs torch (newest frame) | 1-1: mean \|Δ\| 1.84, max 55, 8.4 % px > 8; 1-2: mean 2.84, max 70, 12.7 % px > 8 |
| Same-seed DDQN, base `d855fff` vs branch (`--total-steps 1500 --burnin 200 --deterministic --device cuda --max-steps-per-episode 300`) | `metrics.csv` identical with `wall_time` dropped (6 episodes, 434 updates, incl. mean_loss / mean_q), `checkpoint_final.pt` weights `torch.equal` |
| `pop_learn_stats` vs mean of per-update values (selftest check 6, cpu + cuda, 33 updates) | max rel diff 0.0; documented tolerance ≤ ~1e-13 rel (float64 summation order only), far below the 6 significant digits in metrics.csv |
| All selftests (`baseline_ddqn.selftest`, `mario_common.selfcheck`, `shaping.selfcheck`, `ppo_sb3.selftest`, `generalization/selfcheck.py`) | pass |
| Flag smoke runs (PPO subproc 2 envs + DDQN, `--resize-backend cv2 --fast-cores --torch-threads N`) | finished; `config.cpu` and `resize_backend` recorded; `fast_cores: true` on this PC |

Timings, **under load**:
| Measurement | Result |
|---|---|
| per env step, 1-1 (`check_a3.py`, interleaved) | old 23.3 ms, new torch 18.3 ms (**1.28×**), new cv2 6.2 ms (**3.8×**) |
| per env step, 1-2 | old 30.3, new torch 30.8 (no gain visible), new cv2 6.1 ms |
| DDQN `learn()` at batch 32 on the 1080 (`learn_every 1`, 10 interleaved blocks of 100 updates) | 3.38 → 2.99 ms per update (−0.38 ms, −11 %) without the 2 `.item()` |

The torch-resize step is very noisy under load (20 torch threads competing with other processes; see
A1); the cv2 path avoids it entirely, which is why its gain is much larger here than the 1.25× of §1.6.
Re-measure on an idle PC (§6) before quoting numbers.

### 8.3 What remains / findings
- **PPO workers still import torch with cv2 (A3c).** Probe (`env_method` on a wrapper that reports
  `"torch" in sys.modules` at the start of the env factory): with SB3 `SubprocVecEnv`, torch is already
  loaded **before** the factory runs, also for a factory that never touches `ppo_sb3`. Cause: the
  spawned worker unpickles `stable_baselines3.common.vec_env.subproc_vec_env._worker`, which runs
  `stable_baselines3/__init__.py` (imports A2C, PPO, … → torch); on top, spawn re-imports the main
  module (`ppo_sb3.train` / `train_ppo.py`, torch + SB3 at the top). With gymnasium `AsyncVectorEnv`
  (spawn) and `resize_backend="cv2"` the worker stays torch-free (checked); with `"torch"` it loads it.
  So today A3 saves the grayscale/resize CPU time per worker but **not** the ~1.7 GB commit per worker.
  Getting that needs a small VecEnv adapter around a torch-free worker (gymnasium `AsyncVectorEnv` +
  an SB3 `VecEnv` facade), a separate change.
- **Remaining syncs in the DDQN update path:** none of `.item()` / `float()` / `.cpu()` on a device
  tensor. The grep hits left are `done.float()` and `(...).float()` in `td_target` (device dtype casts,
  no sync), and `.tolist()` in `pop_learn_stats` (once per episode, by design). One implicit sync per
  update remains: `ReplayBuffer.sample` copies 5 **pageable** numpy arrays with `.to(device,
  non_blocking=True)`; CUDA stages pageable H2D copies synchronously w.r.t. the stream. Fixing that is
  A6 (pinned staging buffer). The `.item()` in `greedy_action` (act) stays: the action is needed on the
  host.
- Not done here: A4, A5, A6, any C item. `baruh/perf/fast_env.py` stays a prototype (its Q16 grayscale
  is not exact; the public env now has an exact, faster one).
