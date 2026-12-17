"""Print an episode's decisions compactly: python epx.py CALLDIR EP [FROM TO]"""
import sys

import numpy as np

A = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
d, e = sys.argv[1], int(sys.argv[2])
t = np.load(f"{d}/trace.npz")
rows = np.flatnonzero(t["episode"] == e)
a = int(sys.argv[3]) if len(sys.argv) > 3 else 0
b = int(sys.argv[4]) if len(sys.argv) > 4 else len(rows)
out = []
for k in range(a, min(b, len(rows))):
    i = rows[k]
    q = t["q"][i]
    o = np.argsort(-q)
    out.append(f"[{k}] x{t['x_before'][i]} {A[t['action'][i]]}{'*' if t['random'][i] else ''} "
               f"(2nd {A[o[1]]} -{q[o[0]] - q[o[1]]:.2f})")
for s in range(0, len(out), 6):
    print("  ".join(out[s:s + 6]))
