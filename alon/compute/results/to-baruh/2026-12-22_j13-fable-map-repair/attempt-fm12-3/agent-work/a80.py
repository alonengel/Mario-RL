"""Which of the five 'pit ahead' features of cell (6,7) answers to which pit position?  P(active) and mean value by the first pit
column on the map (scrolling pictures only), for the two ordinary pits and for the staircase pit.  Pool of calls 3-6."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool6.npz"); c3low, S, X = z["c3low"].astype(np.float32), z["S"], z["x"]
P = S[:, 3]
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)
first = np.where(pitcol.any(1), pitcol.argmax(1), -1)
moving = ~((S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2)))
zones = {"ordinary pits": ((X >= 900) & (X <= 1140)) | ((X >= 1180) & (X <= 1420)), "staircase pit": (X >= 2280) & (X <= 2460)}
feats_ = (52, 58, 23, 0, 34, 48, 41, 33)
for zn, zm in zones.items():
    print(f"\n{zn}: first pit col -> n | " + " | ".join(f"ch{k}" for k in feats_) + "   (P(>0.3) / mean)")
    for c in (15, 14, 13, 12, 11, 10):
        m = zm & moving & (first == c)
        if m.sum() < 5: continue
        print(f"   col {c}: n={int(m.sum()):4d} | " + " | ".join(f"{np.mean(c3low[m, k, 2, 7] > 0.3):.2f}/{c3low[m, k, 2, 7].mean():.2f}" for k in feats_))
