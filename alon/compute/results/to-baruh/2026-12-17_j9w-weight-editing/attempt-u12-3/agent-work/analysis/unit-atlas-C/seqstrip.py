"""Consecutive zoomed frames of one episode with a few unit activations: python seqstrip.py EP FROM TO U1 [U2 ...]
-> img/seq_e<EP>_<FROM>_<TO>.png"""
import sys

import numpy as np

from alib import HERE, NAMES, draw_text, grid, load_all, save_png

e, a0, a1 = map(int, sys.argv[1:4])
us = [int(v) for v in sys.argv[4:]]
S, R0 = 3, 20
d = load_all()
t, h, ep, x, qmax, scr = d["t"], d["h"], d["ep"], d["x"], d["qmax"], d["scr_col"]
r = np.flatnonzero(ep == e)
tiles = []
for p in range(a0, min(a1, len(r))):
    i = r[p]
    pic = t["picture"][i][R0:]
    im = np.stack([np.repeat(np.repeat(pic, S, 0), S, 1)] * 3, -1).astype(np.uint8)
    c = int(np.clip(scr[i] * S, 0, im.shape[1] - 3))
    im[-6:, c:c + 3] = (255, 255, 0)
    lab = np.zeros((im.shape[0] + 28, im.shape[1], 3), np.uint8)
    lab[:im.shape[0]] = im
    draw_text(lab, im.shape[0] + 2, 2, f"p{p} x{x[i]} {NAMES[t['action'][i]]} q{qmax[i]:.0f}", scale=2)
    draw_text(lab, im.shape[0] + 15, 2, " ".join(f"{u}:{h[i, u]:.0f}" for u in us), scale=2)
    tiles.append(lab)
img = grid(tiles, cols=5)
name = f"seq_e{e}_{a0}_{a1}.png"
save_png(HERE / "img" / name, img)
print("saved", name, img.shape)
