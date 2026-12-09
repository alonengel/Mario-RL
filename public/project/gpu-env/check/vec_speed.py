import sys, time, numpy as np, torch
sys.path.insert(0, r"A:/courses/reinforcement learning/project/Mario-RL-rec/public/project/src")
import os; os.environ["MARIO_ACTIONS"] = "simple7"
from baseline_ddqn.env import ACTIONS
from gpu_env.nesle_vec import NesleVecEnv
LV = "1-1,1-2,1-3,1-4,2-2,2-3,2-4,3-1,3-2,3-4,4-1,4-3,5-2,5-3,5-4,6-1,6-3,7-2,7-3,8-1,8-2,8-3".split(",")
for n in (512, 2048):
    v = NesleVecEnv(LV, n, ACTIONS, r"A:/courses/reinforcement learning/project/gpu-nes/states"); v.reset(); rng = np.random.default_rng(0)
    for _ in range(3): v.step(rng.integers(7, size=n))
    torch.cuda.synchronize(); t = time.perf_counter(); k = 12
    for _ in range(k): v.step(rng.integers(7, size=n))
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / k
    print(f"{n} games: {n/dt:,.0f} steps/s ({dt*1000:.0f} ms per step of all games)"); del v; torch.cuda.empty_cache()
