"""cProfile ~N env steps through baseline_ddqn.env.make_env (single process, CPU), plus
micro-timings of each wrapper stage. Light: one process, <= ~60 s.

    PYTHONPATH=public/project/src python baruh/perf/profile_env.py [--steps 2000] [--threads N]
"""
from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time

import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = leave default)")
a = p.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)
print("torch threads:", torch.get_num_threads())

from baseline_ddqn.env import make_env  # noqa: E402

env = make_env("1-1", seed=0)
obs, info = env.reset(seed=0)
rng = np.random.default_rng(0)


def run(n):
    global obs, info
    for _ in range(n):
        obs, r, term, trunc, info = env.step(int(rng.integers(2)))
        if term or trunc:
            obs, info = env.reset()


run(50)  # warm-up
pr = cProfile.Profile()
t0 = time.perf_counter()
pr.enable()
run(a.steps)
pr.disable()
wall = time.perf_counter() - t0
print(f"\n{a.steps} agent steps in {wall:.2f} s under cProfile -> {a.steps / wall:.0f} steps/s")
s = io.StringIO()
st = pstats.Stats(pr, stream=s).sort_stats("cumulative")
st.print_stats(28)
print(s.getvalue())
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
print(s.getvalue())

# --- un-profiled timings of each stage, per call ------------------------------------------
t0 = time.perf_counter()
run(a.steps)
wall = time.perf_counter() - t0
print(f"no profiler: {a.steps / wall:.0f} agent steps/s ({wall / a.steps * 1e6:.0f} us/step)")

base = env.unwrapped
base.reset()
N = 2000
t0 = time.perf_counter()
for _ in range(N):
    _, _, t, tr, _ = base.step(1)
    if t or tr:
        base.reset()
emu = (time.perf_counter() - t0) / N
print(f"raw emulator frame (unwrapped SuperMarioBrosEnv.step): {emu * 1e6:.0f} us  -> x4 = {4 * emu * 1e6:.0f} us/agent step")

frame = np.ascontiguousarray(base.screen)
w = np.array([0.2125, 0.7154, 0.0721])
def gray(fr):
    return np.sum(np.multiply(fr, w), axis=-1).astype(np.uint8)
def tresize(g):
    x = torch.from_numpy(np.ascontiguousarray(g)).float()[None, None]
    x = F.interpolate(x, size=(84, 84), mode="bilinear", antialias=True, align_corners=False)
    return x[0, 0].round_().clamp_(0, 255).to(torch.uint8).numpy()
g = gray(frame)
def tm(fn, arg, n=2000):
    fn(arg)
    t0 = time.perf_counter()
    for _ in range(n):
        fn(arg)
    return (time.perf_counter() - t0) / n * 1e6
print(f"grayscale (gymnasium formula, float64): {tm(gray, frame):.0f} us")
for th in sorted({1, torch.get_num_threads()}):
    torch.set_num_threads(th)
    print(f"torch resize 240x256->84x84 antialias, {th:2d} threads: {tm(tresize, g):.0f} us")
try:
    import cv2
    print(f"cv2.resize INTER_AREA: {tm(lambda x: cv2.resize(x, (84, 84), interpolation=cv2.INTER_AREA), g):.0f} us")
    print(f"cv2.cvtColor RGB2GRAY: {tm(lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), frame):.0f} us")
except ImportError:
    print("cv2 not installed")
env.close()
