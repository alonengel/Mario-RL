"""Where is the game's processor when a GPU step ends? For the two start states of diag_variants.py (V1 = docs
state + RAM from nes-py, V2 = the wrapper's make_states state) the console state is exported after every frame
and the program counter (PC), stack pointer (S) and PPU status are printed.

SMB waits for the next picture in an endless loop at $8057; its once-per-picture routine (NMI) starts at $8082.

usage: python diag_pc_phase.py <docs state file> <state dir> [frames]
"""
import gzip
import os
import sys

import numpy as np
import torch  # noqa: F401
import gym_super_mario_bros
from nesle._cuda_core import CudaBatch
from gpu_env.nesle_vec import make_states

docs_state, state_dir = sys.argv[1], sys.argv[2]
frames = int(sys.argv[3]) if len(sys.argv) > 3 else 12
ROM = open(os.path.join(os.path.dirname(gym_super_mario_bros.__file__), "_roms", "super-mario-bros.nes"), "rb").read()
STATE = gzip.decompress(open(docs_state, "rb").read())
FCS = make_states(["1-1"], state_dir)["1-1"].read_bytes()
e = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
e.reset(seed=0)
R0 = np.array(e.unwrapped.ram, dtype=np.uint8).copy()
e.close()


def parse(data):
    """Chunks of the exported state (Baruh's export_fcs): {chunk tag: {name: bytes}}."""
    assert data[:4] == b"FCS\xff", data[:4]
    pos, out = 16, {}
    while pos < len(data):
        tag, size = data[pos], int.from_bytes(data[pos + 1:pos + 5], "little")
        body, p, subs = data[pos + 5:pos + 5 + size], 0, {}
        while p < len(body):
            name = body[p:p + 4].rstrip(b"\0").decode("ascii", "replace")
            n = int.from_bytes(body[p + 4:p + 8], "little")
            subs[name] = body[p + 8:p + 8 + n]
            p += 8 + n
        out[tag] = subs
        pos += 5 + size
    return out


def regs(b):
    s = parse(bytes(b.export_fcs(0)))
    cpu, ppu = s[1], s[3]
    return (int.from_bytes(cpu["PC"], "little"), cpu["S"][0], cpu["P"][0], ppu["PPUR"][2], ppu["PPUR"][0])


for label, make in (("V1 docs state + RAM copy", lambda: CudaBatch(1, 1, ROM, STATE)),
                    ("V2 make_states state", lambda: CudaBatch(1, 1, ROM, [FCS], np.array([0], dtype=np.uint8)))):
    b = make()
    b.reset()
    if label.startswith("V1"):
        for a in np.nonzero(b.ram()[0] != R0)[0]:
            b.poke_ram(int(a), int(R0[a]))
    rows = []
    pc, s, p, st, ctrl = regs(b)
    rows.append(f"start: PC ${pc:04X} S ${s:02X} P ${p:02X} PPU status ${st:02X} ctrl ${ctrl:02X} frame counter {int(b.ram()[0][9])}")
    for k in range(1, frames + 1):
        b.step(np.array([0x80], np.uint8), render_frame=False, copy_obs=False)
        pc, s, p, st, ctrl = regs(b)
        rows.append(f"frame {k}: PC ${pc:04X} S ${s:02X} PPU status ${st:02X} frame counter {int(b.ram()[0][9])}")
    print(f"== {label}")
    for r in rows:
        print("  ", r)
    del b
src = parse(FCS)
print("make_states file: chunks", {k: {n: len(v) for n, v in subs.items()} for k, subs in src.items()})
