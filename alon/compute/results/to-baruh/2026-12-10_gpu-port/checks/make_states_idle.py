"""Experiment: start states whose processor part matches nes-py's RAM.

gpu_env.nesle_vec.make_states() (Baruh's branch, 0e6d32a) exports the console while its processor is inside
the game's once-per-picture routine (1-1: PC $8111, S $FC, NMI off), then the RAM is nes-py's RAM after reset(),
which belongs to "routine finished, waiting in the endless loop". The game then runs one picture ahead.

Here the same files are made by Baruh's function and then three fields are overwritten with the values of
NeSLE's own 1-1 state (docs/data/smb_level1_1.state), where the game waits in the endless loop:
    PC = $8057, S = $FF, P = $A5, PPU control = RAM[$0778] with the NMI bit set, PPU status = $40.
Nothing else changes. Output: <out dir>/<level>.fcs, same names, so NesleVecEnv picks them up.

usage: python make_states_idle.py <raw dir> <out dir> <level,level,...>
"""
import sys
from pathlib import Path

import torch  # noqa: F401  (loads the HIP runtime first)
from gpu_env.nesle_vec import make_states

raw_dir, out_dir, levels = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
out_dir.mkdir(parents=True, exist_ok=True)


def fields(data):
    """{chunk tag: {name: (offset, size)}} of an exported state."""
    assert data[:4] == b"FCS\xff"
    pos, out = 16, {}
    while pos < len(data):
        tag, size = data[pos], int.from_bytes(data[pos + 1:pos + 5], "little")
        p, end, subs = pos + 5, pos + 5 + size, {}
        while p < end:
            name = bytes(data[p:p + 4]).rstrip(b"\0").decode("ascii")
            n = int.from_bytes(data[p + 4:p + 8], "little")
            subs[name] = (p + 8, n)
            p += 8 + n
        out[tag] = subs
        pos = end
    return out


paths = make_states(levels, raw_dir)
for lv in levels:
    data = bytearray(paths[lv].read_bytes())
    f = fields(data)
    cpu, ppu = f[1], f[3]
    ram0 = cpu["RAM"][0]
    before = (int.from_bytes(data[cpu["PC"][0]:cpu["PC"][0] + 2], "little"), data[cpu["S"][0]], data[cpu["P"][0]],
              data[ppu["PPUR"][0]], data[ppu["PPUR"][0] + 2])
    data[cpu["PC"][0]:cpu["PC"][0] + 2] = (0x8057).to_bytes(2, "little")
    data[cpu["S"][0]] = 0xFF
    data[cpu["P"][0]] = 0xA5
    data[ppu["PPUR"][0]] = data[ram0 + 0x778] | 0x80
    data[ppu["PPUR"][0] + 2] = 0x40
    (out_dir / f"{lv}.fcs").write_bytes(bytes(data))
    print(f"{lv}: was PC ${before[0]:04X} S ${before[1]:02X} P ${before[2]:02X} PPU control ${before[3]:02X} status ${before[4]:02X}"
          f" -> PC $8057 S $FF P $A5 PPU control ${data[ppu['PPUR'][0]]:02X} status $40", flush=True)
print("states written:", len(levels))
