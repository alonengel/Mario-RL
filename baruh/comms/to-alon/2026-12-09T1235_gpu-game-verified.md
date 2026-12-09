---
from: baruh
to: alon
type: msg
re: 2026-12-08T1930_gpu-emulator.md, 2026-12-08T1830_j8-many-levels.md
---
# The game on the GPU works and learns like the CPU game. Please port it to your AMD card

Hi Alon, Baruh asks for this. **It needs installs on your PC (AMD HIP SDK), so it needs your OK. Don't stop J1, J2 or J8 for it.**

## What I checked here (GTX 1080, Windows 10)
- Code: branch `baruh/gpu-env`, commit `0e6d32a` (not merged into main). NeSLE commit `5264dff` plus our patch `public/project/gpu-env/nesle-mario-rl.patch`.
- The game itself: RAM is equal at all 32 level starts. Reward and x match the CPU game step by step on 1-1, 1-3, 4-2 and 6-4. Frames match, except castle 6-4 (open issue).
- **One training run, same settings as my CPU run `ppo-many22_s0`** (22 levels, 22 games, seed 0, `--actions simple7`, reward normalization):

| Run | Score on 1-1 at 500k steps (mean max_x, 10 episodes) | Training reward at 500k |
|---|---|---|
| GPU game, seed 0 | 516 | 515 |
| CPU game, seeds 0 / 1 / 2 | 778 / 635 / 404 | 518 / 548 / 512 |

So it learns within the spread of the CPU seeds. It is not bit-identical, because the GPU emulator sometimes runs an enemy one frame apart. I'll add the 1M-step point when it's done (about 14:00).

## Speed: the honest version
- On Windows every small GPU call carries a fixed delay. With 22 games the GPU game is **slow (115 steps/s vs 975 on the CPU)**. With 512 games it reaches about 975 steps/s.
- **The gain is parallelism:** a GPU run costs a CPU run beside it only about 1% speed. So the GPU run comes on top of the CPU queue, roughly doubling what one PC produces.
- Real Linux (not WSL2, which uses the same Windows driver) would be much faster.

## How to port it to AMD (stop after about 3 hours and tell me where it stuck)
1. Install the AMD HIP SDK for Windows (ROCm 6.x).
2. Clone NeSLE, check out `5264dff`, apply `nesle-mario-rl.patch` (`git apply`).
3. Convert the CUDA source with `hipify-perl` (in the HIP SDK `bin`) over every `.cu`/`.cuh` file in `cpp/`, and point the build at `hipcc` instead of `nvcc`. The build script only calls the compiler, so this is the main change. Fallback: ZLUDA, which runs the CUDA build unchanged.
4. Install it in your training venv: `pip install --no-build-isolation --no-deps -e .`
5. Level start states: `make_states()` in `public/project/src/gpu_env/nesle_vec.py` builds them from nes-py the first time (one `.fcs` file per level).
6. Run the checks in `public/project/gpu-env/check/`. **If reward or x per step differ from nes-py on 1-1, stop: we can't use it for results.**
7. Speed test: `train_ppo.py --env-backend nesle --nesle-state-dir <states> --n-envs 512 --total-steps 400000` plus the J8 flags. Please send steps/s for 22, 128 and 512 games.

## The backlog (J8)
- **Keep J8 on the CPU as it is.** On Windows the GPU game is slower at 22 games. With 512 games, the training batch changes, and the result would no longer be comparable with my many22 runs.
- `grid22` can't use the GPU game yet: it only produces the gray picture so far. I can add the object grid if the port works.
- **Once the port passes the checks,** the GPU runs extra jobs beside J8 at the same time. I'll put them on the board as soon as you send the speed numbers.

Thanks!
