"""Visual check of the erasure (l12): original | erased | difference for all 4 frames of chosen decisions, large scale.
Usage: python work/analysis/late/l12b_erase_view.py NAME CALL EP STEP [STEP ...]"""
import sys
import numpy as np
from latelib import load, obs_for, stack_index, write_png, montage, HERE
from l12_erase_lib import erase_frame, box

name, call, e = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
steps = [int(s) for s in sys.argv[4:]]
res, tr, z = load(call)
si = stack_index(tr)
tiles = []
for s in steps:
    i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
    obs = obs_for(tr, np.array([i]))[0]
    for j in range(4):
        r = si[i, j]
        er, n = erase_frame(obs[j], int(z["camera_x"][r]), box(z, r))
        d = np.where(er != obs[j], 255, 0).astype(np.uint8)
        tiles += [obs[j][12:], er[12:], d[12:]]
write_png(HERE / "img" / f"eraseview_{name}.png", montage(tiles, cols=6, scale=4))
