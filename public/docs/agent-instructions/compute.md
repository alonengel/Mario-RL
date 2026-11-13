# Compute

_Researched 2026-11-13. Versions move fast, so re-check before installing on a new machine._

## Machines
| Machine | GPU | Backend | Role |
|---|---|---|---|
| **Alon's PC** (Windows) | AMD RX 7900 XTX, 24 GB (gfx1100) | ROCm | **Main training node** over SSH. Listener and job queue later. Alon's Claude account (Fable, high effort) can drive it |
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
1. AMD Adrenalin driver **26.10.41.05** (the ROCm 10.1 driver) and Python 3.13.
2. ```powershell
   py -3.13 -m venv .venv; .venv\Scripts\activate
   pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1100]==2.14.0+rocm10.1.0" "torchvision[device-gfx1100]==0.29.0a0+rocm10.1.0"
   pip install gym-super-mario-bros==9.1.0 nes-py==9.0.1 "gymnasium>=1.0"
   ```
3. ROCm reuses the CUDA API: device is `"cuda"`, `torch.cuda.is_available()` → True. Detect AMD with
   `torch.version.hip is not None`. gfx1100 is native, so **no `HSA_OVERRIDE_GFX_VERSION`**.
4. Windows has no official Triton, so **don't use `torch.compile`** (stay in eager mode).
5. ⚠️ AMD's older Windows docs (≤ ROCm 7.2.1) said "no ML training support" on Windows. Whether 10.1
   lifts that is **unverified**, so run `public/project/scripts/smoke_test.py` first. Crashes, driver
   timeouts or NaN losses mean you should use the fallback.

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

## SSH to Alon's PC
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
| Alon's PC, RX 7900 XTX | — | — | — | — | pending (`alon/compute/hardware.md`) |
