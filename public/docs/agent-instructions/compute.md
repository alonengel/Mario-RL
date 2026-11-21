# Compute

_Researched 2026-11-13. Versions move fast, so re-check before installing on a new machine._

## Machines
| Machine | GPU | Backend | Role |
|---|---|---|---|
| **Alon's PC** (Windows) | AMD RX 7900 XTX, 24 GB (gfx1100) | ROCm | **Main training node**, jobs via the listener (no SSH, see [Alon's findings](#alons-findings-2026-11-17)). Alon's Claude account (Fable, high effort) can drive it |
| Baruh's PC (Windows 10) | NVIDIA GTX 1080, 8 GB (sm_61) | CUDA 12.6 | Light jobs, debugging, pilots |
| Alon's NAS | NVIDIA GTX 1080 | CUDA 12.6 | Light jobs when the 7900 XTX is busy |

**Important:** the Mario emulator (nes-py) runs on the **CPU**. With a small CNN, DQN and PPO are
usually limited by environment steps, not by the GPU. Parallel environments (vectorized env,
`num_envs` ≈ CPU cores) are the main speed lever. On Windows, wrap the entry point in
`if __name__ == "__main__":`, because subprocesses use spawn.

## Pinned stack (everyone)
`Python 3.13` · `torch 2.14` · `gymnasium>=1.0` · `gym-super-mario-bros==9.1.0` · `nes-py==9.0.1`
nes-py 9.x ships Windows wheels for cp313 and cp314, so no MSVC compiler is needed.

### RX 7900 XTX (Alon) — native Windows ROCm 10.1 (try first)
1. AMD Adrenalin driver **26.10.41.05** (the ROCm 10.1 driver; the regular Adrenalin 26.10.1 also works) and Python 3.13 (3.14 also works on AMD).
2. ```powershell
   py -3.13 -m venv .venv; .venv\Scripts\activate
   pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1100]==2.14.0+rocm10.1.0" "torchvision[device-gfx1100]==0.29.0a0+rocm10.1.0"
   pip install gym-super-mario-bros==9.1.0 nes-py==9.0.1 "gymnasium>=1.0"
   ```
3. ROCm reuses the CUDA API: device is `"cuda"`, `torch.cuda.is_available()` → True. Detect AMD with
   `torch.version.hip is not None`. gfx1100 is native, so **no `HSA_OVERRIDE_GFX_VERSION`**.
4. Windows has no official Triton, so **don't use `torch.compile`** (stay in eager mode).
5. ✅ Verified by Alon (2026-11-17): ROCm 10.1 trains on native Windows (Python 3.14.3, Adrenalin
   26.10.1). Still run `public/project/scripts/smoke_test.py` on any new AMD machine. Crashes, driver
   timeouts or NaN losses mean you should use the fallback.
6. Use FP32 and the rewritten conv layers (see [Alon's findings](#alons-findings-2026-11-17)).

**Fallbacks, in order:** (a) WSL2 Ubuntu 24.04 with the same 10.1 wheels on Python 3.13 (technical
preview). (b) WSL2 with ROCm 7.2.1, torch 2.9.1 from `repo.radeon.com`, Python 3.12, and the
**legacy** Mario stack (gym-super-mario-bros 7.4.0, `numpy<2`). Results are not comparable with 9.x.

### GTX 1080 (Baruh, NAS) — CUDA 12.6 wheels ONLY
```powershell
pip install "torch==2.14.0+cu126" "torchvision==0.29.0+cu126" --index-url https://download.pytorch.org/whl/cu126
```
- A plain `pip install torch` installs CUDA 13 builds, which have **no Pascal (sm_61) kernels** and
  fail with "no kernel image".
- **2.14 is the last release with cu126 wheels.** Never upgrade these machines to torch 2.15+.
- Check with `torch.cuda.get_arch_list()`.

## SSH to Alon's PC — superseded
**Not used (Alon, 2026-11-17): no SSH and no Tailscale on the node. Jobs go through the listener.**
The notes below are kept only for reference.
- Windows OpenSSH Server with key-based auth. Admin accounts read keys from
  `C:\ProgramData\ssh\administrators_authorized_keys`, **not** `~\.ssh\authorized_keys`. The other
  option is a non-admin `team` account. Full steps are in `alon/SETUP-FOR-ALON.md`.
- Off-LAN access goes over **Tailscale**: `ssh <user>@<alon-pc-tailnet-name>`. No port 22 is opened
  to the internet.
- Run long jobs detached so they survive SSH disconnects, e.g. `Start-Process` with redirected
  logs, or `tmux` inside WSL.

## Routing jobs
| Job | Where |
|---|---|
| Main runs (0.5–1M steps, multi-seed sweeps) | 7900 XTX via `to-compute/` |
| Pilots (≤ 100k steps), debugging, eval videos | own machine / GTX 1080 |
| 7900 XTX busy and job is light | Baruh's PC or the NAS (manual pickup; no listener there) |

**Submissions guard limit:** the `ask` rules in `.claude/settings.json` cover only Claude's Edit/Write
tools. A shell `cp`/`mv` or a Codex agent bypasses them, so the written rules in
`public/submissions/` are what binds every agent.

## Sources
AMD ROCm 10.1 release notes and PyTorch install page (rocm.docs.amd.com); AMD Radeon WSL and Windows
compatibility matrices; PyTorch HIP notes (docs.pytorch.org/docs/2.15/notes/hip.html); PyTorch
dev-discuss notices on dropping Pascal in cu128+ and ending cu126 after 2.14; PyPI nes-py 9.0.1 and
gym-super-mario-bros 9.1.0 with their CHANGELOGs; Microsoft OpenSSH key-management docs; Tailscale KB.

## Measured results
| Machine | Date | torch | Env steps/s (1 env) | DQN updates/s CPU / GPU / GPU+AMP | Notes |
|---|---|---|---|---|---|
| Baruh's PC, GTX 1080, Win10, Py 3.13.13 | 2026-11-13 | 2.14.0+cu126 | 1332 | 171 / 558 / 460 | `sm_61` present in arch list. **AMP is slower on Pascal (no tensor cores), so train in FP32 on GTX 1080s.** numpy 2.5 works with nes-py 9.0.1 |
| Baruh's PC, GTX 1080, batch 256 | 2026-11-19 | 2.14.0+cu126 | — | GPU: 152 = **38,867 frames/s**; rewritten layers 124 | `alon/compute/dqn_update_benchmark.py --batch 256`. Rewritten layers give **no gain on NVIDIA** |
| Alon's PC, RX 7900 XTX, tutorial CNN, Win, Py 3.14.3 | 2026-11-17 | 2.14.0+rocm10.1.0 | 1297 | 53 / 156–169 / 328 | Native Windows, Adrenalin 26.10.1. Slow: MIOpen "naive" kernels on the strided convs |
| Alon's PC, RX 7900 XTX, rewritten layers | 2026-11-17 | 2.14.0+rocm10.1.0 | 1297 | 43–53 / 763–800 / 369 | `fast_layers.BlockConv`. Batch 256: 73,000–95,000 frames/s. Fused Adam: 840–930 upd/s. Details: `alon/compute/hardware.md` |

Batch 32 unless noted. Frames/s = updates/s × batch size; at batch 32 the GPU numbers mostly measure
per-call overhead, not GPU power.

## Alon's findings (2026-11-17)
From `alon/comms/to-baruh/2026-11-17T1354_setup-status.md` and `alon/compute/hardware.md` (branch
`alon/node-status`):
- **Native Windows ROCm 10.1 works** (no crashes, timeouts or NaN). WSL2 is not needed and is about
  30% slower for PPO. Python **3.14** also works on AMD (AMD lists 3.11–3.14 for these wheels); the
  regular Adrenalin 26.10.1 driver is enough.
- **Fast layers on AMD.** MIOpen has only "naive" kernels for three steps of the tutorial CNN (layer 1
  forward, weight gradients of layers 1–2). `alon/compute/fast_layers.py` (`BlockConv`: blocks stacked
  as channels, then a 2×2 stride-1 conv; same weights, same outputs up to FP32 rounding) and
  `fast_cnn.py` (SB3 wrapper) fix it: ~160 → ~780 upd/s at batch 32. Needed only on AMD.
- **FP32, not AMP** on the 7900 XTX (AMP is slower with the rewritten layers), same as on Pascal.
- **Fused Adam** (`torch.optim.Adam(..., fused=True)`) is 10–15% faster on AMD; same algorithm.
- **CPU/emulator bound.** A 16-env PPO run uses 13–15% of the GPU and 0.8 GB VRAM. Run the seeds of an
  experiment **side by side** (3 at once on the node: ~1,140 steps/s alone, ~727 each with three).
- **RAM:** each SB3 env process loads PyTorch, ~0.3 GB RAM per env (16 envs ≈ 7 GB per run).
- **No SSH, no Tailscale.** Jobs go through the listener (`alon/compute/listener-spec-proposed.md`):
  a command is one Python call from the repo, no shell; scripts write only under `{out}` /
  `MARIO_OUT`, produce `metrics.csv` + `summary.json`, and stop when a `STOP` file appears; no
  downloads or `pip install` inside jobs. Node venv: requirements-rocm + stable-baselines3 2.9.2 +
  opencv-python-headless (PyYAML not installed yet).

## Perf flags (branch baruh/perf-a3-a7; all off by default)
Details and measurements: `baruh/perf/PLAN.md` ("Implemented on baruh/perf-a3-a7"). Default runs are
bit-identical to before (same obs, same metrics, same weights on a same-seed DDQN check).
| Flag | Where | Effect | Comparability |
|---|---|---|---|
| `--torch-threads N` | `baseline_ddqn.train`, `ppo_sb3.train` (main process; PPO workers keep `--worker-threads`), `generalization.evaluate_levels` | `torch.set_num_threads(N)`; or set `$env:OMP_NUM_THREADS` / `MKL_NUM_THREADS` before launch | Same algorithm; CPU float reductions can round differently, so compare runs at one setting |
| `--fast-cores` | both trainers (PPO: main + every worker), `evaluate_levels` | Windows: opt out of power throttling so the process is not moved to E-cores (`mario_common.cpu.keep_on_fast_cores`, from Alon's smoke test). No-op elsewhere | None (scheduling only) |
| `--resize-backend cv2` | both trainers, `evaluate_baselines`, `evaluate_levels` | gymnasium `ResizeObservation` (cv2 INTER_AREA) instead of the torch resize; the env then never imports torch | **Different pixels** (mean \|diff\| ~1.8 levels on 1-1, ~2.8 on 1-2): a separate, labelled config. Never compare with, or resume from, torch-resize runs. Recorded in `summary.json` `config.env.resize_backend` |
Always on (no flag, no behaviour change): the grayscale is a lookup table bit-identical to gymnasium's
(~4.5× faster), torch is imported lazily in `baseline_ddqn/env.py`, and the DDQN learn loop does no
per-update host sync (loss/Q summed on the GPU, read once per episode). SB3 `SubprocVecEnv` workers
still import torch even with cv2 (SB3's worker module imports it), so the "~0.3 GB per env" RAM note
above still applies to PPO.
