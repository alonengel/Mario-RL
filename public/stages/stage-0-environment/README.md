# Stage 0 — Environment setup (any teammate machine, from zero)

Goal: your machine runs the pinned stack and the team smoke test. Handing this to an agent? Use
[AI-SETUP-PROMPT.md](AI-SETUP-PROMPT.md). Things that are **not** in git (media, venvs, checkpoints,
runs) are listed in [ASSETS.md](ASSETS.md). Running long trainings (local job queue, resume after a
crash or reboot, determinism): [RUNNING.md](RUNNING.md).

Pinned stack: Python 3.13 · torch 2.14 · gymnasium ≥ 1.0 · gym-super-mario-bros 9.1.0 · nes-py 9.0.1.
Background and sources: [compute.md](../../docs/agent-instructions/compute.md).

## Member status

| Member | Machine | Status | Date | Notes |
|---|---|---|---|---|
| Baruh | GTX 1080, Windows 10 | ✅ | 2026-11-13 | Python 3.13.13, torch 2.14.0+cu126, `requirements-cu126.txt` |
| Alon | RX 7900 XTX, Windows | ✅ | 2026-11-17 | Python 3.14.3, Adrenalin 26.10.1, ROCm 10.1 native Windows, FP32 + fast layers |
| Michelle | ? | ⏳ | — | |
| Ori | ? | ⏳ | — | |

Update your row through a PR once your smoke test passes.

## 1. Prerequisites
- Git, and a clone of the repo (accept the GitHub collaborator invite first).
- Python **3.13** from python.org (Windows: the `py` launcher). On AMD, 3.14 also works.
- nes-py 9.x ships Windows wheels for cp313 and cp314, so **no MSVC compiler** is needed.
- A GPU driver: NVIDIA (any recent driver that supports CUDA 12.6) or AMD Adrenalin 26.10.x.

## 2. Pick your path

| Your GPU | Requirements file | Key rules |
|---|---|---|
| NVIDIA GTX 10xx (Pascal, sm_61), e.g. GTX 1080 | `public/project/requirements-cu126.txt` | CUDA 12.6 wheels only. **Never torch 2.15+** (no cu126 builds, and CUDA 13 has no Pascal kernels). Train in FP32: AMP is slower on Pascal |
| Newer NVIDIA (RTX 20xx to 40xx) | `requirements-cu126.txt` works too | Keep torch 2.14 so results stay comparable. **RTX 50xx (Blackwell, sm_120) is not in the cu126 arch list** (it ends at sm_90): ask Baruh first, it needs a cu128 build of torch 2.14 |
| AMD RX 7900 XTX (gfx1100) | `public/project/requirements-rocm.txt` | Native Windows works (Alon, 2026-11-17), WSL2 not needed and slower. Python 3.13 or 3.14. FP32, not AMP. Use the fast conv layers (`alon/compute/fast_layers.py`, proposed for `public/project/src/`). No `torch.compile`, no `HSA_OVERRIDE_GFX_VERSION` |
| No GPU / CPU only | `public/project/requirements-common.txt` + `pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu` | Fine for env work, pilots and evaluation; send real training to the compute node |

## 3. Create the venv OUTSIDE the repo
Venvs never go inside the clone (they are big and must not be committed). Example layout:
`<somewhere>/mario-rl/Mario-RL/` (the clone) and `<somewhere>/mario-rl/venvs/mario-<backend>/`.

Windows (PowerShell), from the repo root:
```powershell
py -3.13 -m venv ..\venvs\mario-cu126          # or mario-rocm / mario-cpu
..\venvs\mario-cu126\Scripts\python.exe -m pip install --upgrade pip
..\venvs\mario-cu126\Scripts\python.exe -m pip install -r public\project\requirements-cu126.txt
```
For AMD replace the file with `requirements-rocm.txt` (use `py -3.14` if you prefer 3.14).

Linux (notes): `python3.13 -m venv ../venvs/mario-cu126 && ../venvs/mario-cu126/bin/pip install -r
public/project/requirements-cu126.txt`. ROCm on Linux/WSL2 uses the same `requirements-rocm.txt`
wheels; on WSL2 Alon measured PPO about 30% slower than native Windows.

## 4. Check the install
```powershell
..\venvs\mario-cu126\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```
- GTX 1080: version ends in `+cu126` and `sm_61` is in the arch list.
- AMD: `torch.version.hip` is not `None`; the device is still called `"cuda"`.

## 5. Run the smoke test
From the repo root:
```powershell
..\venvs\mario-cu126\Scripts\python.exe public\project\scripts\smoke_test.py
```
It prints the Python/torch/backend versions, runs 500 random steps of `SuperMarioBros-1-1-v0`, and
times DQN-style updates of the tutorial CNN on CPU, GPU and GPU+AMP. Reference numbers are in the
"Measured results" table of [compute.md](../../docs/agent-instructions/compute.md#measured-results).

## 6. Report back
Write a message in **your own** outbox (e.g. `<you>/comms/to-baruh/YYYY-MM-DDTHHMM_stage0-setup.md`,
format in [comms-protocol.md](../../docs/agent-instructions/comms-protocol.md)) with the full smoke-test
output, your GPU/CPU/RAM, OS, Python version and any deviation from the pins. Then open a PR that
updates your row in the table above.

## Exit criteria (per machine)
- [ ] venv lives outside the repo; `git status` shows nothing new from the install
- [ ] torch 2.14 with the right backend (`+cu126`, `+rocm10.1.0` or CPU)
- [ ] `smoke_test.py` prints the env line (not `FAILED`) and `final loss finite=True` on every device
- [ ] smoke-test output sent through your comms outbox
- [ ] your row in the member table is ✅ (via PR)

## Troubleshooting
| Symptom | Fix |
|---|---|
| `no kernel image is available` on a GTX 10xx | You got a CUDA 13 / PyPI build. Reinstall from `requirements-cu126.txt` (exact `+cu126` pins) |
| 7900 XTX slower than a GTX 1080 at batch 32 | Expected with the tutorial CNN (MIOpen "naive" kernels on strided convs). Use the fast layers |
| Windows subprocess errors with vectorized envs | Wrap the entry point in `if __name__ == "__main__":` (spawn start method) |
| RAM runs out with many envs | Each SB3 env process loads PyTorch, about 0.3 GB RAM each. Use fewer envs |
