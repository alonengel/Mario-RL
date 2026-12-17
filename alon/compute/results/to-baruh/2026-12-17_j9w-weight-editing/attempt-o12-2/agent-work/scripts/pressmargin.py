"""Margin of each greedy jump press over its no-A counterpart, by x region.  python pressmargin.py CALLDIR"""
import sys

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
NOA = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}
d = sys.argv[1]
t = np.load(f"{d}/trace.npz")
ep, act, xb, q, rnd = t["episode"], t["action"], t["x_before"], t["q"], t["random"]
regions = [(0, 240, "open start"), (240, 262, "goomba1 jump"), (262, 440, "blocks/pipe1 appr"), (440, 900, "pipes"),
           (900, 1060, "after pipe4 (open)"), (1060, 1140, "pit1 edge"), (1140, 2000, "later")]
rows = []
for i in range(1, len(ep)):
    if ep[i] == ep[i - 1] and not rnd[i] and HAS_A[act[i]] and not HAS_A[act[i - 1]]:
        rows.append((xb[i], q[i, act[i]] - q[i, NOA[act[i]]], act[i]))
rows = np.array(rows)
for a, b, n in regions:
    m = (rows[:, 0] >= a) & (rows[:, 0] < b)
    v = rows[m, 1]
    if len(v):
        print(f"{n:20s} presses {len(v):3d}  margin over no-A counterpart: p10 {np.percentile(v, 10):5.2f} median {np.median(v):5.2f} p90 {np.percentile(v, 90):5.2f}  frac<0.5 {np.mean(v < 0.5):.0%} frac<1 {np.mean(v < 1):.0%}")
