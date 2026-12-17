"""How often does the step-1 network steer LEFT while airborne in playing mode (qmax >= 30), by x region, in both
calls (exact try1 greedy on all valid rows; recorded state table for airborne)? Also the gap to the best right action.
Usage: python work/analysis/late/l16_left_air.py"""
import numpy as np
from latelib import load, short, HERE

L_ACT = [6, 7, 8, 9]
R_ACT = [1, 2, 3, 4]
bins = [0, 200, 330, 420, 615, 740, 915, 1110, 1150, 1250, 1380, 1430, 1600, 2000]
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    q = c["q"]
    g = q.argmax(1)
    x = tr["x_before"][r]
    air = z["airborne"][r].astype(bool)
    play = q.max(1) >= 30
    left = np.isin(g, L_ACT)
    gapLR = q[:, L_ACT].max(1) - q[:, R_ACT].max(1)
    print(f"call {call}")
    print("  x bin       air-play n  greedy-left %  median L-R gap of left rows | ground-play n greedy-left %")
    for a, b in zip(bins[:-1], bins[1:]):
        m = (x >= a) & (x < b) & play
        ma, mg = m & air, m & ~air
        la = ma & left
        print(f"  {a:4d}-{b:4d}  {ma.sum():6d}   {100*la.sum()/max(ma.sum(),1):5.1f}%   {np.median(gapLR[la]) if la.any() else float('nan'):+.2f}"
              f"   | {mg.sum():6d}  {100*(mg & left).sum()/max(mg.sum(),1):5.1f}%")
