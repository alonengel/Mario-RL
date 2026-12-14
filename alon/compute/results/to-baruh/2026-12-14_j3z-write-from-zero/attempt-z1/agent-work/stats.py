"""Statistics of a recorded call, to understand the game (no weights involved).  stats.py CALL"""
import sys
from collections import Counter

import numpy as np

call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
n = len(ep)


def mario(p):
    ys, xs = np.nonzero(p == 3)
    if len(ys) == 0:
        return None
    return int(ys.max()), int(xs[ys.argmax()]), len(ys)


pos = [mario(p) for p in pic]
rows = np.array([p[0] if p else -1 for p in pos])
cols = np.array([p[1] if p else -1 for p in pos])
size = np.array([p[2] if p else 0 for p in pos])
same = ep[1:] == ep[:-1]
dx = (x[1:] - x[:-1])[same]
print("dx per decision:", sorted(Counter(dx.tolist()).items()))
print("mario col:", sorted(Counter(cols.tolist()).items()))
print("mario row:", sorted(Counter(rows.tolist()).items()))
print("mario cells:", sorted(Counter(size.tolist()).items()))
# x within tile vs col: check col = (x+8)//16 - t0
print("x_before range", x.min(), x.max())
# on-ground row-10 walking speed
g = same & (rows[1:] == 10) & (rows[:-1] == 10)
print("dx when row 10 -> 10:", sorted(Counter((x[1:] - x[:-1])[g].tolist()).items()))
# jump profiles: for each press on ground (row unchanged before), print the following rows and actions
print("jump profiles (rows after a press on the ground; actions):")
shown = 0
for i in range(3, n - 16):
    if ep[i + 15] != ep[i] or ep[i - 2] != ep[i]:
        continue
    if act[i] == 1 and act[i - 1] == 0 and rows[i] == rows[i - 1] == rows[i - 2] and pic[i][rows[i] + 1, cols[i]] == 1:
        if shown < 60:
            print(f" ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} rows", rows[i:i + 16].tolist(), "act", act[i:i + 16].tolist(),
                  "dx", (x[i + 1:i + 16] - x[i:i + 15]).tolist())
        shown += 1
print("presses found", shown)
