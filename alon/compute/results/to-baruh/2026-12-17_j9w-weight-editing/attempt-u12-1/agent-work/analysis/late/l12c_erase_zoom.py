"""Zoomed crop of the newest frame, original vs erased (l12_erase_lib), for one decision.
Usage: python work/analysis/late/l12c_erase_zoom.py NAME CALL EP STEP R0 R1 C0 C1"""
import sys
import numpy as np
from latelib import load, obs_for, stack_index, write_png, montage, HERE
from l12_erase_lib import erase_frame, box

name, call, e, s, r0, r1, c0, c1 = sys.argv[1], *map(int, sys.argv[2:9])
res, tr, z = load(call)
si = stack_index(tr)
i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
obs = obs_for(tr, np.array([i]))[0]
tiles = []
for j in range(4):
    r = si[i, j]
    er, n = erase_frame(obs[j], int(z["camera_x"][r]), box(z, r))
    tiles += [obs[j][r0:r1, c0:c1], er[r0:r1, c0:c1]]
    print(f"frame {j}: {n} px erased; Mario box {box(z, r)}")
write_png(HERE / "img" / f"erasezoom_{name}.png", montage(tiles, cols=2, scale=10))
