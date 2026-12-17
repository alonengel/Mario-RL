"""Side-by-side 4-frame observations at k1 of the MID jump for deaths and passes (rows 12..84, scale 4), plus the
pixel difference of each observation from the mean of the 7 (to see what differs). Writes img/k1_compare.png.
Usage: python work/analysis/late/l18_k1_compare.py"""
import numpy as np
from latelib import load, obs_for, write_png, montage, HERE

CASES = [(1, 9, 131), (1, 10, 225), (1, 13, 125), (0, 9, 134), (1, 3, 200), (1, 5, 296), (1, 24, 300)]
obs = []
for call, e, s in CASES:
    res, tr, z = load(call)
    i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
    o = obs_for(tr, np.array([i]))[0]
    obs.append(o)
    print(f"c{call} e{e} s{s}: cam {[int(z['camera_x'][i - k]) for k in (3, 2, 1, 0)]} x {[int(tr['x_before'][i - k]) for k in (3, 2, 1, 0)]}"
          f" ft {[int(z['mario_row_bottom'][i - k]) for k in (3, 2, 1, 0)]}")
tiles = []
for o in obs:
    tiles += [o[j][12:] for j in range(4)]
write_png(HERE / "img" / "k1_compare.png", montage(tiles, cols=4, scale=3))
