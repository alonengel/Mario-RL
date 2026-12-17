"""Print camera and Mario column for decisions, and convert given picture columns to level x.
Also lists dark-pixel (grey < 60) column runs in the ground band rows 64-72 (Goomba feet/eyes) with their level x.
Usage: python work/analysis/late/l21_colpos.py CALL EP STEP [STEP ...]"""
import sys
import numpy as np
from latelib import load, S

call, e = int(sys.argv[1]), int(sys.argv[2])
res, tr, z = load(call)
for s in map(int, sys.argv[3:]):
    i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
    cam = int(z["camera_x"][i])
    p = tr["picture"][i]
    band = p[62:73]
    dark = (band < 60).any(0)
    runs, j = [], 0
    while j < 84:
        if dark[j]:
            k = j
            while k + 1 < 84 and dark[k + 1]:
                k += 1
            rr = np.flatnonzero((band[:, j:k + 1] < 60).any(1)) + 62
            runs.append(f"cols {j}-{k} x {cam + j * S:.0f}-{cam + (k + 1) * S:.0f} rows {rr.min()}-{rr.max()}")
            j = k + 1
        else:
            j += 1
    print(f"s{s} x {tr['x_before'][i]} cam {cam} mario col {z['mario_col_pred'][i]:.1f} ft {z['mario_row_bottom'][i]} | dark: " + "; ".join(runs))
