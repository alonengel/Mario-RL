# The game on the GPU (NeSLE): status 2026-12-09

Work in progress, not used for any result yet. Our training runs the NES emulator (nes-py) on the CPU, as the PyTorch
tutorial and the public agents do. [NeSLE](https://github.com/hbofz/NeSLE) (MIT, commit `5264dff`) runs it on the GPU.

## Setup (Baruh's PC, no admin rights needed after the Build Tools)
- CUDA 12.6 compiler from NVIDIA's redistributable zips (`cuda_nvcc`, `cuda_cudart`, SHA-256 checked) in `project/gpu-nes/cuda`.
- MSVC: Visual Studio 2022 Build Tools (installed by Baruh).
- `nesle-mario-rl.patch`: nes-py's colour palette (frames then match nes-py's), and `CudaBatch.export_fcs(env)`, which
  saves a console state (the inverse of the existing loader).
- Build: `NVCC=<cuda>/bin/nvcc.exe NESLE_CUDA_ARCH=sm_61 pip install --no-build-isolation --no-deps -e .`

## Checked (scripts in `check/`)
| Question | Result |
|---|---|
| Same gameplay as nes-py from the same RAM? | 1-1: identical over 6 sequences of up to 600 steps (only the frame counter drifts by 1) |
| All 32 levels startable? | Yes: boot like nes-py, copy nes-py's RAM, save. RAM equal at every start |
| Gameplay per level | Identical on 14 of 32 over two 500-step random runs; elsewhere an enemy 1 px off or a frame apart |
| Pictures | Equal to nes-py's except a few pixels (status-bar split line); **6-4 differs in about half its pixels: open** |
| Reward and position per step (`gpu_env/nesle_vec.py` vs `make_env`) | Equal on 1-1, 1-3, 4-2, 6-4 |
| Speed, GTX 1080, Windows | Game alone 41,000 steps/s; with pictures and our preprocessing 3,500 (2,048 games); PPO end to end about 975 with 512 games, as fast as the CPU |

## Why it is not faster on Windows
Every small GPU operation between emulator launches costs a fixed delay under the Windows display driver (NeSLE's
KNOWN_ISSUES.md: "Windows/WDDM training-throughput ceiling"). Linux does not have it (NeSLE reports 31,000 steps/s
end to end on an A100). Options: Linux/WSL2, or fusing the reward and preprocessing into fewer GPU calls.

`src/gpu_env/nesle_vec.py` and `--env-backend nesle` in `train_ppo.py` (off by default) are the training side.

## 2026-12-10: start states fixed (found by Alon)
Alon found that `make_states()` saved the console with the processor inside the game's once-per-frame NMI routine
(PC `$810E`-`$8117`, S `$FC`, NMI off) while the RAM copied from nes-py belongs to "waiting in the idle loop", so
the GPU game ran one frame ahead of nes-py. The 12-09 row "Reward and position per step: equal on 1-1" above was
wrong: the old `vec_vs_cpu.py` stopped at the episode end before comparing that step, and its state folder was
already filled. `make_states()` now sets five values to the idle loop with the NMI on (Alon's correction; cached
files are repaired on first use). Check: `check/states_from_scratch.py` (states built in a new empty folder),
400 steps, action seeds 11, 12, 13, GTX 1080. Runs with the same reward, x and episode end:

| Buttons | Level | Before | After |
|---|---|---|---|
| right2 | 1-1 | 0/3 | 3/3 |
| right2 | 1-3, 4-2 | 3/3 each | 3/3 each |
| right2 | 6-4 | 2/3 | 3/3 |
| simple7 | 1-1, 2-2, 8-1 | 0/3 each | 3/3 each |
| simple7 | 1-2 | 0/3 | 1/3 (first difference at step 8-9, x 52 vs 53 / 15 vs 16) |
| simple7 | 1-3, 1-4, 6-4 | 3/3 each | 3/3 each |
| simple7 | 4-2 | 3/3 | 1/3 (same step 8-9 difference as 1-2) |

Same totals as Alon's on the RX 7900 XTX (right2 8/12 -> 12/12, simple7 20/24 after). Still open: 1-2 and 4-2
(both start with the walk into a pipe), and the 6-4 pictures (about half the pixels differ; 1-4 shows the same).

## 2026-12-13: both open points solved
**1-2 and 4-2 (and 2-2, 7-2).** They do not start with a walk into a pipe; Mario drops in from the top. nes-py's RAM
after `reset()` is a snapshot from the middle of the game's NMI routine: the frame counter is up, the 7 random-number
bytes are partly shifted, and that frame's sprites and game logic have not run. The idle-loop states of 12-10 skipped
that rest. Where Mario stands still at the start this changes nothing visible; where he is falling the GPU game was
one frame late. `make_states()` now resumes inside the routine, at the byte where nes-py stopped (program counter,
X, Y, carry). It finds the byte per level by playing nes-py's first 24 frames and raises unless exactly one fits.
State files are now `<level>.nmi.fcs`; older ones are ignored.

**Castle pictures (1-4, 6-4, all x-4).** A bug in NeSLE's renderer: "no background here" was the value 0, but `$00`
is also a colour (grey, the brick shadows), so those pixels got the black backdrop. `nesle-mario-rl.patch` now uses
a separate value. **The module must be rebuilt** for this one.

Check: `check/states_from_scratch.py`, GTX 1080, runs with the same reward, x and episode end.

| Buttons | Levels | Action seeds | Same |
|---|---|---|---|
| simple7 | the 8 of 12-10 | 11, 12, 13 (400 steps) | 24/24 (12-10: 20/24) |
| right2 | the same 8 | 11, 12, 13 (400 steps) | 24/24 |
| simple7 | all 32 | 21, 22, 23 (500 steps) | 96/96 |
| right2 | all 32 | 21, 22, 23 (500 steps) | 96/96 |

| Observation pixels that differ | Before | After |
|---|---|---|
| 1-4, 6-4 | 44-51% | 1.4-1.6% |
| 1-2, 2-2, 4-2 | 0.4-1.7% | 0.4-1.7% |
| 1-1, 1-3, 8-1 | 0.03-0.4% | 0.03-0.4% |

Still different: the first picture of an episode on many levels (a few dozen of 7,056 pixels in the status bar).
PPO trains end to end on it (one short run: 262,144 steps, 512 games, 128-step rollouts, batch 2,048, 1,767 steps/s on
the GTX 1080; not the settings of the 12-09 speed rows, so not comparable with them). Default CPU training is
bit-identical with and without this branch (4,096 steps). The GPU game is still not used for any result.
