"""Fresh A presses made while standing near a pipe-3/4 base (x 709..722 or 885..898): hold length, direction and
whether the pipe was cleared within 16 decisions. python work/analysis/pipe-zone/basejumps.py"""
import numpy as np

from jumps import standing
from pz import HAS_A, HAS_L, HERE, SHORT, load_trace

t, res = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
X, A, R, E = t["x_before"], t["action"], t["random"], t["episode"]
top = mp["top"]
n_ok = n_all = 0
for e in range(30):
    rows = np.flatnonzero(E == e)
    x = X[rows].astype(int)
    a = A[rows]
    for p in range(1, len(rows)):
        xb = next((b for b in (722, 898) if b - 13 <= x[p] <= b), None)
        if xb is None or not (HAS_A[a[p]] and not HAS_A[a[p - 1]]) or not standing(x[p], top[rows[p]]):
            continue
        h = 0
        while p + h < len(rows) and HAS_A[a[p + h]]:
            h += 1
        ok = bool((x[p:min(len(rows), p + 16)] > xb + 3).any())
        n_all += 1
        n_ok += ok
        nxt = " ".join(SHORT[v] for v in a[p:p + 6])
        print(f"ep {e:2d} pos {p:4d} x {x[p]} block {xb}: {SHORT[a[p]]}{'*' if R[rows[p]] else ''} after {SHORT[a[p - 1]]}"
              f"{'*' if R[rows[p - 1]] else ''}; hold {h:2d}; next {nxt:28s} -> {'CLEARED' if ok else 'not cleared'}")
print(f"{n_ok} of {n_all} standing fresh presses near a base cleared the pipe")
