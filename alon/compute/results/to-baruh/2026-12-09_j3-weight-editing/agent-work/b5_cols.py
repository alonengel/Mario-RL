"""Mario's column on the screen (from the pictures) in chosen x windows, per episode. usage: b5_cols.py CALL X0 X1 [X0 X1 ...]"""
import sys

import numpy as np

call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz")
L = np.load(f"work/lab_{call:03d}.npz")
col, x, ep = L["col"], t["x_before"], t["episode"]
for k in range(2, len(sys.argv), 2):
    x0, x1 = int(sys.argv[k]), int(sys.argv[k + 1])
    print(f"x in [{x0},{x1}]: median column of Mario per episode (number of pictures where he was found)")
    allc = []
    for e in np.unique(ep):
        m = (ep == e) & (x >= x0) & (x <= x1) & (col >= 0)
        if m.sum():
            allc.append(int(np.median(col[m])))
            print(f"  ep {e:2d}: {int(np.median(col[m])):3d} ({int(m.sum())}) min {col[m].min()} max {col[m].max()}")
    print("  histogram of the per-episode medians:", dict(zip(*np.unique(allc, return_counts=True))))
