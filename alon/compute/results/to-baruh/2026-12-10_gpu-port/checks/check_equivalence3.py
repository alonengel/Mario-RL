"""Does NeSLE's console (HIP build) play 1-1 exactly like nes-py? Baruh's check/equivalence.py + equivalence3.py
(branch baruh/gpu-env, 0e6d32a) in one file, with the state file path as an argument. Logic unchanged:
raw CudaBatch with 4 frames per step, RAM set equal to nes-py's after reset(), six button sequences,
RAM fields compared after every step.

usage: python check_equivalence3.py <path to NeSLE docs/data/smb_level1_1.state>
"""
import gzip
import os
import sys
import time

import numpy as np
import torch  # noqa: F401  (loads the HIP runtime first)
import gym_super_mario_bros
from nesle._cuda_core import CudaBatch

ROMF = os.path.join(os.path.dirname(gym_super_mario_bros.__file__), "_roms", "super-mario-bros.nes")
ROM = open(ROMF, "rb").read()
STATE = gzip.decompress(open(sys.argv[1], "rb").read())
F = {"x": lambda r: int(r[0x6D]) * 256 + int(r[0x86]), "y": lambda r: int(r[0xCE]), "xspd": lambda r: int(r[0x57]),
     "state": lambda r: int(r[0x0E]), "timer": lambda r: int(r[0x7F8]) * 100 + int(r[0x7F9]) * 10 + int(r[0x7FA]),
     "enemy_x": lambda r: tuple(int(r[0x6E + k]) * 256 + int(r[0x87 + k]) if r[0x0F + k] else -1 for k in range(5)),
     "frame": lambda r: int(r[0x09])}
rng = np.random.default_rng(0)
seqs = [np.full(600, 0x80, np.uint8), np.where(rng.random(600) < .5, 0x80, 0x81).astype(np.uint8),
        rng.choice(np.array([0x00, 0x80, 0x81, 0x82, 0x83, 0x01, 0x40], np.uint8), 600)]


def nespy(seq):
    e = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
    e.reset(seed=0)
    out = [{k: f(e.unwrapped.ram) for k, f in F.items()}]
    for a in seq:
        for _ in range(4):
            _, _, te, tr, _ = e.step(int(a))
            if te or tr:
                break
        out.append({k: f(e.unwrapped.ram) for k, f in F.items()})
        if te or tr:
            break
    e.close()
    return out


e0 = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
e0.reset(seed=0)
R0 = np.array(e0.unwrapped.ram, dtype=np.uint8).copy()
e0.close()


def nesle(seq, frameskip=4):
    b = CudaBatch(1, frameskip, ROM, STATE)
    b.reset()
    diff = np.nonzero(b.ram()[0] != R0)[0]
    for a in diff:
        b.poke_ram(int(a), int(R0[a]))
    assert (b.ram()[0] == R0).all()
    out = [{k: f(b.ram()[0]) for k, f in F.items()}]
    for a in seq:
        for _ in range(4 // frameskip):
            b.step(np.array([a], np.uint8), render_frame=False, copy_obs=False)
        out.append({k: f(b.ram()[0]) for k, f in F.items()})
    return out, len(diff)


rng = np.random.default_rng(1)
seqs += [rng.choice(np.array([0x00, 0x80, 0x81, 0x82, 0x83, 0x01, 0x40], np.uint8), 2000) for _ in range(3)]
names = ("hold right", "right / right+jump", "7 random A", "7 random B", "7 random C", "7 random D")
for frameskip in (4, 1):
    print(f"== NeSLE frames per kernel call: {frameskip}", flush=True)
    ok = 0
    for name, s in zip(names, seqs):
        p = nespy(s)
        g, nd = nesle(s, frameskip)
        n = min(len(p), len(g))
        K = [k for k in F if k != "frame"]
        bad = next((i for i in range(n) if any(p[i][k] != g[i][k] for k in K)), None)
        fd = next((i for i in range(n) if p[i]["frame"] != g[i]["frame"]), None)
        drift = sorted({(g[i]["frame"] - p[i]["frame"]) % 256 for i in range(n)})
        print(f"{name}: {nd} RAM bytes copied, nes-py ran {len(p) - 1} steps, first gameplay difference at step {bad} "
              f"(frame counter from {fd}; drift values seen {drift[:8]})" + ("" if bad is None else f": {p[bad]} vs {g[bad]}"), flush=True)
        ok += bad is None
    print("identical sequences:", ok, "of", len(seqs), flush=True)
