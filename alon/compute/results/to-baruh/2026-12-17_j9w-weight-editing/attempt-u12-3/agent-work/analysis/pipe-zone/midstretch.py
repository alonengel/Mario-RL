"""Action mix of the policy between pipe 2 and pipe 3 (first pass, x 600..700) and between pipe 3 and pipe 4
(x 770..880), and in the open run before pipe 2 (x 450..540) for comparison. python work/analysis/pipe-zone/midstretch.py"""
import numpy as np

from pz import NAMES, load_trace

t, res = load_trace(0)
Q, X, A, R, E = t["q"], t["x_before"], t["action"], t["random"], t["episode"]
for lo, hi in ((450, 540), (600, 640), (640, 700), (770, 880)):
    acts = []
    for e in range(30):
        rows = np.flatnonzero(E == e)
        ks = np.flatnonzero((X[rows] >= lo) & (X[rows] <= hi))
        if not len(ks):
            continue
        # first contiguous pass only
        k = ks[0]
        while k < len(rows) and lo <= X[rows[k]] <= hi:
            if not R[rows[k]]:
                acts.append(int(A[rows[k]]))
            k += 1
    acts = np.array(acts)
    h = {NAMES[a]: round(float((acts == a).mean()), 2) for a in range(12) if (acts == a).any()}
    print(f"x {lo}-{hi} first pass, policy decisions n={len(acts)}: {h}")
