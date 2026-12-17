"""Picture of the transplanted pixels of the flash test (c30, pair call-2 game 16 s46 / call-3 game 12 s44, same cameras):
img/flash_mask.png = for each of the 4 frames: A, B, and the transplant mask (white) drawn on B.
Usage: python work/analysis/critic/c33_flash_mask.py"""
import numpy as np

from crlib import HERE, load, obs_for, write_png, montage

D = {c: load(c) for c in (2, 3)}


def get(c, ep, st):
    d = D[c]
    i = int(np.flatnonzero((d["episode"] == ep) & (d["step"] == st))[0])
    o = obs_for(d["tr"], d["rows"][i:i + 1])[0]
    boxes = [(int(d["mario_row_bottom"][i - 3 + k]), float(d["mario_col_pred"][i - 3 + k])) for k in range(4)]
    return o, boxes


oa, ba = get(2, 16, 46)
ob, bb = get(3, 12, 44)
m = np.abs(oa.astype(int) - ob.astype(int)) > 12
m[:, :12, :] = False
for k in range(4):
    for (bot, col) in (ba[k], bb[k]):
        c0, c1 = max(int(col) - 5, 0), min(int(col) + 6, 84)
        m[k, max(bot - 9, 0):min(bot + 3, 84), c0:c1] = False
m[:, 60:, 60:] = False
imgs = []
for k in range(4):
    over = ob[k].copy()
    over[m[k]] = 255
    imgs += [oa[k], ob[k], over]
write_png(HERE / "img" / "flash_mask.png", montage(imgs, cols=3, scale=3))
rows, cols = np.nonzero(m.any(0))
print("mask pixels per frame:", m.sum((1, 2)).tolist())
for r0, r1 in ((12, 40), (40, 60), (60, 84)):
    sel = (rows >= r0) & (rows < r1)
    if sel.any():
        print(f"rows {r0}-{r1}: cols {sorted(set(cols[sel].tolist()))[:3]}..{sorted(set(cols[sel].tolist()))[-3:]}, "
              f"n {sel.sum()}")
