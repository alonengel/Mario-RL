"""Print full Q vectors for decisions of an episode in an x window (first time reaching it), relative to best.
python qat.py CALLDIR X0 X1 [N] [EPS comma]"""
import sys

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 4
t = np.load(f"{d}/trace.npz")
eps = [int(s) for s in sys.argv[5].split(",")] if len(sys.argv) > 5 else sorted(set(t["episode"].tolist()))
print("ep  k   x    act    Qbest | " + " ".join(f"{s:>5s}" for s in S))
for e in eps:
    rows = np.flatnonzero(t["episode"] == e)
    xs = t["x_before"][rows]
    k = np.flatnonzero((xs >= x0) & (xs <= x1))
    if not len(k):
        continue
    for j in range(k[0], min(k[0] + N, len(rows))):
        i = rows[j]
        q = t["q"][i]
        print(f"{e:2d} {j:3d} {xs[j]:4d} {S[t['action'][i]]:>4s}{'*' if t['random'][i] else ' '} {q.max():7.2f} | " + " ".join(f"{v - q.max():5.2f}" for v in q))
    print()
