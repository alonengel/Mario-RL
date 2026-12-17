"""For each episode print the decisions with x in [X0, X1] (first pass only):
python window.py CALLDIR X0 X1 [maxn]"""
import json
import sys

import numpy as np

A = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
maxn = int(sys.argv[4]) if len(sys.argv) > 4 else 40
t = np.load(f"{d}/trace.npz")
res = json.load(open(f"{d}/result.json"))
for r in res["episodes"]:
    e = r["episode"]
    rows = np.flatnonzero(t["episode"] == e)
    xs = t["x_before"][rows]
    k = np.flatnonzero((xs >= x0) & (xs <= x1))
    if not len(k):
        continue
    k = k[:maxn]
    s = " ".join(f"{xs[j]}{S[t['action'][rows[j]]]}{'*' if t['random'][rows[j]] else ''}" for j in k)
    print(f"ep{e:2d} max{r['max_x']:5d} {r['end'][:4]}: {s}")
