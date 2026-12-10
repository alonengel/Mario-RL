"""Which part of the training wrapper (gpu_env.nesle_vec.NesleVecEnv) makes the GPU game leave nes-py on 1-1?
Same buttons for both (the right2 set, seed 11, as in check_vec_vs_cpu.py); nes-py is the raw game, 4 frames per step.

GPU variants, each adding one element of the wrapper:
  V1  docs state + RAM copied from nes-py, b.step(numpy)             (Baruh's raw check: known identical)
  V2  the wrapper's own start state (make_states), b.step(numpy)
  V3  V2, but b.step_device(torch tensor, auto_reset=False, synchronize=True)
  V4  V3 + the wrapper's per-frame timer writes through the torch view of the RAM
  V5  V4 + the wrapper's per-frame RAM reads (reward fields) through the torch view

usage: python diag_variants.py <docs state file> <state dir> [steps] [seed]
"""
import gzip
import os
import sys

import numpy as np
import torch
import gym_super_mario_bros
from nesle._cuda_core import CudaBatch
from gpu_env.nesle_vec import (BUSY_STATES, CHANGE_AREA_TIMER, GAME_MODE, PLAYER_STATE, PRELEVEL_TIMER, make_states)

docs_state, state_dir = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 60
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 11
ROM = open(os.path.join(os.path.dirname(gym_super_mario_bros.__file__), "_roms", "super-mario-bros.nes"), "rb").read()
STATE = gzip.decompress(open(docs_state, "rb").read())
FCS = make_states(["1-1"], state_dir)["1-1"].read_bytes()
F = {"x": lambda r: int(r[0x6D]) * 256 + int(r[0x86]), "y": lambda r: int(r[0xCE]), "xspd": lambda r: int(r[0x57]),
     "state": lambda r: int(r[0x0E]), "timer": lambda r: int(r[0x7F8]) * 100 + int(r[0x7F9]) * 10 + int(r[0x7FA]),
     "enemy_x": lambda r: tuple(int(r[0x6E + k]) * 256 + int(r[0x87 + k]) if r[0x0F + k] else -1 for k in range(5)),
     "frame": lambda r: int(r[0x09])}
K = [k for k in F if k != "frame"]
acts = np.random.default_rng(seed).integers(2, size=steps)
seq = np.where(acts == 0, 0x80, 0x81).astype(np.uint8)  # right2: ["right"], ["right", "A"]

e = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
e.reset(seed=0)
R0 = np.array(e.unwrapped.ram, dtype=np.uint8).copy()
cpu = [{k: f(e.unwrapped.ram) for k, f in F.items()}]
cpu_ram = [R0]
for a in seq:
    for _ in range(4):
        _, _, te, tr, _ = e.step(int(a))
        if te or tr:
            break
    cpu.append({k: f(e.unwrapped.ram) for k, f in F.items()})
    cpu_ram.append(np.array(e.unwrapped.ram, dtype=np.uint8).copy())
    if te or tr:
        break
e.close()
print(f"nes-py: {len(cpu) - 1} steps, last player state {cpu[-1]['state']}, x {cpu[-1]['x']}", flush=True)
dev = torch.device("cuda")


def run(variant):
    if variant == 1:
        b = CudaBatch(1, 1, ROM, STATE)
        b.reset()
        for a in np.nonzero(b.ram()[0] != R0)[0]:
            b.poke_ram(int(a), int(R0[a]))
    else:
        b = CudaBatch(1, 1, ROM, [FCS], np.array([0], dtype=np.uint8))
        b.reset()
    start_diff = int((b.ram()[0] != R0).sum())
    ram_t = torch.utils.dlpack.from_dlpack(b.ram_device()) if variant >= 4 else None
    out = [{k: f(b.ram()[0]) for k, f in F.items()}]
    rams = [b.ram()[0].copy()]
    for a in seq[:len(cpu) - 1]:
        for _ in range(4):
            if variant <= 2:
                b.step(np.array([a], np.uint8), render_frame=False, copy_obs=False)
            else:
                m = torch.tensor([int(a)], dtype=torch.uint8, device=dev)
                b.step_device(m.contiguous(), auto_reset=False, synchronize=True)
            if variant >= 5:
                _ = (ram_t[:, 0x6D].to(torch.int64) * 256 + ram_t[:, 0x86].to(torch.int64)).sum().item()
            if variant >= 4:
                ca = ram_t[:, CHANGE_AREA_TIMER]
                ram_t[:, CHANGE_AREA_TIMER] = torch.where((ca > 1) & (ca < 255), torch.ones_like(ca), ca)
                busy = torch.zeros(1, dtype=torch.bool, device=dev)
                st = ram_t[:, PLAYER_STATE]
                for s in BUSY_STATES:
                    busy |= st == s
                busy |= ram_t[:, GAME_MODE] == 2
                pre = ram_t[:, PRELEVEL_TIMER]
                ram_t[:, PRELEVEL_TIMER] = torch.where(busy, torch.zeros_like(pre), pre)
        r = b.ram()[0]
        out.append({k: f(r) for k, f in F.items()})
        rams.append(r.copy())
    n = min(len(cpu), len(out))
    bad = next((i for i in range(n) if any(cpu[i][k] != out[i][k] for k in K)), None)
    drift = sorted({(out[i]["frame"] - cpu[i]["frame"]) % 256 for i in range(n)})
    ramd = [int((rams[i] != cpu_ram[i]).sum()) for i in range(n)]
    print(f"V{variant}: RAM bytes differing at the start {start_diff}; first gameplay difference at step {bad}; "
          f"frame-counter drift values {drift}; RAM bytes differing at steps 1-6 {ramd[1:7]}, at the last step {ramd[-1]}; "
          f"last player state GPU {out[n - 1]['state']} CPU {cpu[n - 1]['state']}"
          + ("" if bad is None else f"\n     at step {bad}: CPU {cpu[bad]}\n                GPU {out[bad]}"), flush=True)
    del b


for v in (1, 2, 3, 4, 5):
    run(v)
