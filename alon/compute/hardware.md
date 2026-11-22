# Training node — hardware sheet

Measured 2026-11-13 to 2026-11-15.

| Field | Value |
|---|---|
| OS + build | Windows 10 Pro 22H2 (build 19045). AMD's ROCm 10.1 list names only Windows 11 25H2; ROCm runs here all the same |
| CPU (model, cores/threads) | Intel Core i7-13700K, 16 cores (8 performance + 8 efficiency) / 24 threads |
| RAM | 32 GB |
| GPU | AMD Radeon RX 7900 XTX, 24 GB |
| Adrenalin driver version | 26.10.1, the latest WHQL release (packaging version 26.20.15.07, driver 32.0.32015.7029, dated 2026-10-18). Not the dedicated "Adrenalin Edition for ROCm 10.1" package (26.10.41.05, driver 32.0.31041.5005) that AMD's ROCm notes list. That one is older, and ROCm runs on this one, so it was not installed |
| ROCm / torch version | ROCm 10.1.0, torch 2.14.0+rocm10.1.0, torchvision 0.29.0a0+rocm10.1.0 (HIP runtime 7.16.26385) |
| Python version | 3.14.3. The team pin is 3.13. AMD lists 3.11 to 3.14 for these wheels, and gym-super-mario-bros 9.1.0 and nes-py 9.0.1 run on 3.14 |
| Path chosen | native Windows |
| Virtual environment | `D:\mario-node\venv`, outside the repo (until 2026-11-20 `.venv-gpu` inside it; same packages), installed from `public/project/requirements-rocm.txt` plus stable-baselines3 2.9.2 and opencv-python-headless. Exact packages: [pip-freeze-venv-gpu.txt](pip-freeze-venv-gpu.txt) |
| Tailscale machine name | none given: nobody needs to reach the PC |
| SSH user (admin or `team`) | none. SSH is not enabled; jobs come through the listener only |
| Available hours (when is the PC free?) | No fixed hours. Once the listener exists, jobs wait in the repo, are checked, and run while Alon's PC is on and the listener is running |

## Smoke test output

`python public/project/scripts/smoke_test.py`, run in the node's venv (then still `.venv-gpu`):

```
python      3.14.3  (Windows-10-10.0.19045-SP0)
torch       2.14.0+rocm10.1.0
backend     ROCm/HIP 7.16.26385
available   True
device      AMD Radeon RX 7900 XTX
arch list   ['gfx1010', 'gfx1011', 'gfx1012', 'gfx1030', 'gfx1031', 'gfx1032', 'gfx1033', 'gfx1034', 'gfx1035', 'gfx1036', 'gfx1100', 'gfx1101', 'gfx1102', 'gfx1103', 'gfx1200', 'gfx1201', 'gfx1150', 'gfx1151', 'gfx1152', 'gfx1153', 'gfx908', 'gfx90a']
vram        24.0 GiB
env         SuperMarioBros-1-1-v0 obs=(240, 256, 3)  1297 steps/s (1 env, CPU)
dqn bench   cpu  amp=False      53 updates/s  final loss finite=True
dqn bench   cuda amp=False     156 updates/s  final loss finite=True
dqn bench   cuda amp=True      328 updates/s  final loss finite=True
```

That run was before torchvision was installed. Two runs afterwards gave the same GPU figures
(169 and 321 to 328 updates/s), so torchvision makes no difference.

## Notes / issues

### 1. Native Windows ROCm 10.1 trains fine
No crashes, driver timeouts or non-finite losses, including PPO runs of 100,000 steps and six runs
at once. The WSL2 fallback is not needed. MIOpen prints one warning about a missing tuning file
(`gfx110060.HIP.fdb.txt`). It is a packaging mistake in AMD's Windows packages and costs no speed:
AMD's file has no entry for these layers, and a test run with the file supplied changed only the
warning.

### 2. The GPU is slow on the tutorial network as written, and fast with two layers rewritten
With the tutorial CNN the 7900 XTX does about 160 updates/s, against 558 on the GTX 1080.

**The card is healthy.** It does 22 TFLOPS on a float32 matrix multiply and 36 to 50 TFLOPS on large
convolutions.

**The cause is AMD's convolution library on Windows (MIOpen 3.6.1).** It has only a few methods to
choose from, and its own log (`%USERPROFILE%\.miopen\db\*.ufdb.txt`) records which one it uses for
each layer and how long it takes. At batch 256:

| Step | Method it uses | Time |
|---|---|---|
| Layer 1 forward (8x8, stride 4) | `ConvDirectNaiveConvFwd` | 7.9 ms |
| Layer 1 weight gradient | `ConvDirectNaiveConvWrw` | 23.2 ms |
| Layer 2 weight gradient (4x4, stride 2) | `ConvDirectNaiveConvWrw` | 10.0 ms |
| Every other convolution step | Winograd (`ConvBinWinogradRxS...`) | 0.07 to 0.36 ms |

For those three steps its only other option is a GEMM method that is slower still. This PC's log
from the previous ROCm version (464 layer shapes) shows the same short list of methods, so this is
how AMD's Windows build behaves, not a fault in this install.

**It is not a setting.** Checked on 2026-11-14 against the source code of the installed version
(rocm-libraries commit 39d8d603). The fast method, Winograd, accepts only stride 1 or 2, and for
weight gradients only stride 1 (`conv_winoRxS.cpp`, lines 715 to 755). Layer 1 has stride 4 and
layer 2 has stride 2. The other fast float32 methods are limited to older or data-centre cards, and
the newest ones use matrix instructions that have no float32 input on this card. With the library's
detailed log (`MIOPEN_LOG_LEVEL=6`), 79 of 81 methods answer "Not applicable" for the layer 1
forward step and 63 of 65 for each weight gradient. No environment variable adds a method.

**AMD's next version does not close the gap.** The ROCm 10.2 release candidate (10.2.0rc2, tested
in a throw-away environment) has a faster naive method. With it the tutorial network does 316 and
39 updates/s at batch 32 and 256, against 202 and 26 on the installed version in the same session
(fused Adam). The rewritten layers run at the same speed on both (929 and 312) and stay 3 to 8
times faster. AMD has no released or proposed float32 method for the weight gradients on this card
family.

**No third-party backend is a usable replacement.** ZLUDA calls the same library and
torch-directml is frozen at PyTorch 2.4; neither was run. One was run on 2026-11-15 in a throw-away
environment: pytorch_ocl, an OpenCL backend with its own convolution code (PyTorch 2.6, Python
3.12, normal Adam; the package matched the official release, and outputs and gradients matched the
CPU). All numbers are DQN updates/s at batch 32 and 256, measured in one session:

| Setup | Batch 32 | Batch 256 |
|---|---|---|
| pytorch_ocl, tutorial CNN, MSE loss | 515 | 377 |
| pytorch_ocl, tutorial CNN, DQN loss rewritten from supported operations | 427 | 329 |
| pytorch_ocl, tutorial CNN, DQN loss as PyTorch ships it (runs on the CPU there) | 275 | 183 |
| pytorch_ocl, rewritten layers, MSE loss | 500 | 349 |
| AMD's library, tutorial CNN, normal Adam | 186 | 26 |
| AMD's library, rewritten layers, normal Adam | 865 | 317 |
| AMD's library, rewritten layers, fused Adam, tuned (this node's setup) | 911 | 380 |

It runs the tutorial network 3 to 15 times faster than AMD's library does, without the rewrite, so
the slow steps are a limit of AMD's library and not of the card. It is still not faster than this
node's setup, and it has costs: `smooth_l1_loss`, `where` and `clamp` run on the CPU there, fused
Adam does not exist for it, and its packages need PyTorch 2.4 to 2.6 while Stable-Baselines3 2.9.2
needs 2.8 or newer. Not used.

**The fix.** [fast_layers.py](fast_layers.py) writes the two strided layers in an equivalent form:
cut the picture into blocks, stack them as channels, then run a 2x2 stride-1 convolution. It needs
only PyTorch, has the same number of weights and gives the same outputs (largest difference 1e-7
for the whole network). [fast_cnn.py](fast_cnn.py) wraps it for Stable-Baselines3. After the
rewrite every step uses a Winograd method.

| DQN updates/s (frames/s) | Tutorial CNN | Rewritten layers |
|---|---|---|
| CPU, batch 32 | 48 to 54 | 43 to 53 |
| GPU, batch 32 | 156 to 193 (about 5,000) | 763 to 800 (about 25,000) |
| GPU, batch 32, fused Adam | 202 | 843 to 947 (about 28,000) |
| GPU, batch 256 | 21 to 22 (5,400 to 5,500) | 286 to 374 (73,000 to 95,000) |
| GPU, batch 1024 | 5 (5,100) | 73 (75,000) |
| GPU, batch 32, mixed precision, normal Adam | 321 to 374 | 369 to 431 |
| GPU, batch 32, mixed precision, fused Adam | not measured | 634 to 654 |
| GPU, batch 256, mixed precision, fused Adam | not measured | 511 to 542 |

Measured with [dqn_update_benchmark.py](dqn_update_benchmark.py) and the team smoke test.

**Batch size matters.** At batch 32 one update is about 40 very small GPU calls, so the time is
mostly per-call overhead and a faster card helps little. The rewritten network does about 800
updates/s here against 558 for the tutorial network on the GTX 1080. The card's power shows at
larger batches, where it reaches 73,000 to 95,000 frames/s. Compare machines at the batch size the
training will use.

**Settings for this node:**
- Use the rewritten layers and float32. Mixed precision helps the tutorial network, because float16
  has more methods available. With the rewritten layers it is slower at batch 32 (634 against 887
  updates/s, both with fused Adam). At batch 256 it is faster in this benchmark, but only together
  with fused Adam (519 against 379), and a whole PPO run is the same speed either way (note 5). It
  also changes the arithmetic inside the network, and how well an agent learns with it was not
  checked.
- Kernel tuning is already in place. The library can tune its Winograd kernels once per batch size,
  which makes the rewritten network 21% faster at batch 256 and changes nothing at batch 32. This
  PC's database holds the tuned values for batch 32 and 256. For another large batch size, start one
  run with the environment variable `MIOPEN_FIND_ENFORCE=4`, stop it after the first updates and
  remove the variable again. If it stays set, the library tunes again at every start.
- For small batches, create the optimizer with `torch.optim.Adam(..., fused=True)`. It is the same
  algorithm run as one GPU step per tensor: 10 to 15% faster at batch 32, no difference at batch 256.
- Keep the default memory layout.

**Tried without gain:** `MIOPEN_FIND_MODE=1`; bypassing MIOpen (`cudnn.enabled = False`);
installing torchvision; the channels-last layout, in float32 with `PYTORCH_MIOPEN_SUGGEST_NHWC=1`
(10 to 30 times slower) and in mixed precision (at best 421 and 270 updates/s at batch 32 and 256);
pure half precision (`model.half()`: the loss becomes NaN with Adam's default settings); and
replacing the convolutions with slices plus a matrix multiply (slower at every batch size).
`torch.backends.cudnn.benchmark = True` only triggers the kernel tuning described above, repeats
the search in every process, and Stable-Baselines3 switches it off when a model gets a seed. Not
tested: AMD's dedicated ROCm driver, and the third-party backends other than pytorch_ocl. On a CPU
the rewritten network is about 7% slower in a whole PPO run, so it is only worth using on this node.

### 3. CPU work is slower in the ROCm build than in stock PyTorch
On this same PC the team smoke test gives 53 CPU updates/s with the ROCm wheel and 108 with stock
torch 2.12 (CPU). The two builds use different CPU math libraries (the ROCm wheel has OpenBLAS, not
MKL); I did not isolate the cause further. Use the GPU on this node.

### 4. Windows sometimes moves long jobs onto the slow cores
This CPU has 8 fast and 8 slow cores. Windows sometimes treats a busy Python job as background work:
about 8 seconds after it starts, it moves the job to the 8 slow cores and leaves the fast ones idle.
A PPO run in the plain CPU setup then drops from 597 to 291 steps/s, and a CPU run in the ROCm build
stalled completely. It comes and goes; what triggers it is not known.

The fix is one Windows call per process: `keep_on_fast_cores()` in
[mario_smoke_test.py](mario_smoke_test.py). The setting is not inherited, so it must be set in the
main process and in each environment worker. For jobs that come through the listener the node will
set it itself, so job scripts do not call it. **A script that is started by hand, outside the
listener, must still call it.**

### 5. PPO throughput
Stable-Baselines3 PPO with `CnnPolicy`, `n_steps=128`, `batch_size=256`, `n_epochs=4`, level 1-1,
frame-skip 4, measured with [mario_smoke_test.py](mario_smoke_test.py).

| Setup | Agent steps/s |
|---|---|
| GPU, SB3's network, 8 environments | 555 to 577 |
| GPU, rewritten network, 8 environments | 815 |
| GPU, rewritten network, 16 environments | about 1,140 |
| GPU, rewritten network, 24 environments | 1,324 |
| GPU, rewritten network, 32 environments | 1,339 |
| Three runs at once, GPU, rewritten network, 8 environments each | about 585 each, 1,753 total |
| Three runs at once, GPU, rewritten network, 16 environments each | about 727 each, 2,182 total |
| Stock CPU PyTorch, SB3's network, 8 / 16 / 24 environments | 547 to 597 / 697 / 738 |

The 16-environment figure is the last quarter of a 100,000-step run. The 8, 24 and 32-environment
figures and the three-at-once figures come from shorter timing runs (30,000 to 50,000 steps, warm-up
excluded). Numbers drift by about 8% between sessions.

The emulators on the CPU set the pace, not the GPU. During a 16-environment PPO run the trainer uses
13 to 15% of the GPU's compute engine and 0.8 GB of its 24 GB. The way to use more of the card is
more runs side by side.

No GPU setting changes a PPO run. The learning step is about 12% of a run (6 of 47 seconds for
30,000 steps with 8 environments). With freshly tuned kernels, and with mixed precision plus fused
Adam, the same run gave the same speed: 638 to 656 steps/s including start-up in all seven runs
(2026-11-14).

Three runs side by side is the sweet spot: three 1M-step runs at 16 environments each finish together
in about 23 minutes. Six at once (stock network, 4 environments each) raised the total by only 19%
over three while each run took 1.7x longer.

### 6. Emulator speed
One environment gives about 1,300 raw frames/s, which is about 320 agent steps/s at frame-skip 4.
Inside Stable-Baselines3's `SubprocVecEnv`, 8 environments give about 1,580 agent steps/s in total
and 16 give about 2,180.

As independent processes that also convert each frame to 84x84 grayscale, the machine does 279 agent
steps/s with 1 environment, 1,990 with 8, 2,751 with 16 and 3,228 with 24. That last figure is
roughly the ceiling for this CPU.

### 7. Linux under WSL2 is not faster
Compared on 2026-11-13 with identical software on both sides: torch 2.14.0+rocm10.1.0 (MIOpen
3.6.1), stable-baselines3 2.9.2, gym-super-mario-bros 9.1.0 and nes-py 9.0.1. The Linux side is
Ubuntu 24.04 under WSL2 with Python 3.13. ROCm 10.1 finds the GPU there. AMD labels WSL a technical
preview, and its pages disagree about Windows 10 as the host: two name it, two say Windows 11, and
none promises PyTorch there.

| | Native Windows | WSL2 Linux |
|---|---|---|
| Raw GPU speed, float32 matrix multiply | 22.0 TFLOPS | 19.6 TFLOPS |
| 1,000 tiny GPU calls | 2.7 ms | 25.2 ms |
| Layer 1 at batch 256, forward / forward plus backward | 7.3 / 25.7 ms | 7.1 / 25.5 ms |
| Method the library uses for layer 1 | `ConvDirectNaiveConvFwd` | `ConvDirectNaiveConvFwd` |
| DQN updates/s, tutorial CNN, batch 32 | 193 | 161 |
| DQN updates/s, rewritten layers, batch 32 | 834 | 581 |
| DQN updates/s, rewritten layers, batch 32, fused Adam | 874 | 886 |
| DQN updates/s, rewritten layers, batch 256 | 374 | 239 |
| Emulator, agent steps/s, 1 environment | 279 | 271 |
| Emulator, agent steps/s, 4 environments at once | 1,050 | 1,077 |
| PPO, 4 environments, rewritten network, steps/s in the last quarter | 548 | 381 |

The slow first layer is not a Windows problem. Under Linux AMD's library logs the same methods with
the same times, so the gap is its support for this card family. The emulator runs at the same speed
on both. GPU calls cost about nine times more under WSL2, and PPO training is about 30% slower
there. Fused Adam hides the call cost in the DQN benchmark because it makes far fewer calls. An older
ROCm (6.4.4) in the same WSL system showed the same slow layer.

WSL2 on this PC is also limited to 4 CPUs and 16 GB by `.wslconfig`. Native Windows stays the
training setup.
