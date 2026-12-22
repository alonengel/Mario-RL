"""Compact per-decision listing of a stretch of the level for every episode that got there.
    python work/seq.py CALL X_FROM X_TO [EPISODE]
Prints: step, x, feet (row,col), action (* = random), and a G if grounded.
"""
import sys

import numpy as np

ACT = ["--", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]


def feet(m):
    rr, cc = np.nonzero(m == 3)
    if len(rr) == 0:
        return None
    i = int(np.argmax(rr))
    return int(rr[i]), int(cc[i])


t = np.load(f"log/calls/{int(sys.argv[1]):03d}/trace.npz")
x0, x1 = int(sys.argv[2]), int(sys.argv[3])
only = int(sys.argv[4]) if len(sys.argv) > 4 else None
for e in np.unique(t["episode"]):
    if only is not None and e != only:
        continue
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= x0) & (t["x_before"] <= x1))
    if len(idx) == 0:
        continue
    out = []
    for i in idx:
        f = feet(t["picture"][i])
        g = "G" if f and f[0] < 12 and t["picture"][i][f[0] + 1, f[1]] == 1 else " "
        out.append(f"{int(t['x_before'][i])}:{f[0] if f else '-'}{g}{ACT[int(t['action'][i])]}{'*' if t['random'][i] else ''}")
    print(f"ep{int(e):2d}", " ".join(out))
