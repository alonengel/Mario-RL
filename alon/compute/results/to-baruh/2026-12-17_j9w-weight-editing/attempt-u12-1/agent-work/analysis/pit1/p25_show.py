"""Montage of the newest recorded pictures of one game (offline). Dotted white lines = pit-1 edges (x 1104, 1136) and
the pipe-4 left/right edges (912, 944) where on screen; a short black tick under Mario's predicted column (state table).
A thin top bar encodes the action: white = holds A, mid-grey = Left, black = other.
Usage: python p25_show.py NAME CALL EP STEP_FROM STEP_TO [COLS]  -> img/NAME.png
"""
import sys

import numpy as np

from p1lib import HERE, load, write_png, montage, HOLDS_A, HOLDS_L

name, call, e, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 8
res, tr, z = load(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= s0) & (tr["step"] <= s1))
ims = []
for i in m:
    im = tr["picture"][i].astype(np.uint8).copy()
    cam = z["camera_x"][i]
    for lx in (912, 944, 1104, 1136):
        c = int(round((lx - cam) * 84 / 256))
        if 0 <= c < 84:
            im[::3, c] = 255
    mc = z["mario_col_pred"][i]
    if np.isfinite(mc):
        c = int(round(mc))
        if 0 <= c < 84:
            im[80:84, max(0, c - 1):c + 2] = 0
    a = tr["action"][i]
    im[0:2, :] = 255 if HOLDS_A[a] else (128 if HOLDS_L[a] else 0)
    ims.append(im)
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(ims, cols=cols, scale=3))
print(f"img/{name}.png: {len(ims)} frames, steps {tr['step'][m[0]]}-{tr['step'][m[-1]]}, x {tr['x_before'][m[0]]}-{tr['x_before'][m[-1]]}")
print("actions: " + " ".join(f"s{tr['step'][i]}:{['0','R','RA','RB','RAB','A','L','LA','LB','LAB','D','U'][tr['action'][i]]}"
                             f"{'*' if tr['random'][i] else ''}@{tr['x_before'][i]}" for i in m))
