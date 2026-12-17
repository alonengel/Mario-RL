"""Zoomed crops: python a08_zoom.py OUTNAME r0 r1 c0 c1 EP:STEP [EP:STEP ...]"""
import sys
import numpy as np
from common import *
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

t = load_trace()
pic, ep, st, x = t["picture"], t["episode"], t["step"], t["x_before"]
tr = np.load(ROOT / "work" / "agents" / "action-prior" / "mario_track.npz")
top, bot = tr["top"], tr["bot"]
name = sys.argv[1]
r0, r1, c0, c1 = map(int, sys.argv[2:6])
imgs = []
for spec in sys.argv[6:]:
    e, s = map(int, spec.split(":"))
    i = np.flatnonzero((ep == e) & (st == s))[0]
    p = pic[i]
    rgb = np.stack([p, p, p], -1).copy()
    if top[i] >= 0:
        rgb[top[i]:bot[i] + 1, max(c0, 0)] = [0, 255, 0]
    imgs.append(rgb[r0:r1, c0:c1])
    print(spec, "x", x[i], "rows", top[i], bot[i])
write_png(ROOT / "work" / "img" / name, tile(imgs, min(len(imgs), 6)), scale=8)
