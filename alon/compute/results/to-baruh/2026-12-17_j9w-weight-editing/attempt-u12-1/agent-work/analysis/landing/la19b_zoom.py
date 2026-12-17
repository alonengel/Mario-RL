"""Zoomed crops (rows 36-84, cols 16-76, x5) of the 4 frames of chosen observations (call, ep, step), one line each.
Writes img/NAME.png.
Usage: python work/analysis/landing/la19b_zoom.py NAME CALL EP:S [EP:S ...]"""
import sys

import numpy as np

from lalib import HERE, load, obs_for, write_png, montage

name, call = sys.argv[1], int(sys.argv[2])
picks = [tuple(int(v) for v in a.split(":")) for a in sys.argv[3:]]
d = load(call, with_state=False)
imgs = []
for e, s in picks:
    k = np.flatnonzero((d["episode"] == e) & (d["step"] == s))
    o = obs_for(d["tr"], d["rows"][k[0]:k[0] + 1])[0]
    imgs += [o[j, 36:84, 16:76] for j in range(4)]
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=4, scale=5))
print("wrote", name)
