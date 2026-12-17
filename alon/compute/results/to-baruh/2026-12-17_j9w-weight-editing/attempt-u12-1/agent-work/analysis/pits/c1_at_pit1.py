"""Is step 1's C1 unit (unit 0 = relu(pre153 - 12), +0.35 on R+A+B) active in the pit-1 run-up (x 960-1100)?
Lists the rows (both calls, exact cache with the step-1 weights) where it is, with its push on R+A+B.
Usage: python c1_at_pit1.py"""
import numpy as np
from pitlib import load, HERE, SHORT

for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows = c["rows"]
    xb = tr["x_before"][rows]
    h0 = np.maximum(c["pre"][:, 0], 0)
    g = c["Q"].argmax(1)
    m = np.flatnonzero((xb >= 960) & (xb <= 1100) & (h0 > 0))
    print(f"call {call}: rows in x 960-1100: {((xb >= 960) & (xb <= 1100)).sum()}, C1 active in {len(m)}")
    for p in m:
        i = rows[p]
        print(f"  ep{tr['episode'][i]:3d} s{tr['step'][i]:4d} x {xb[p]} feet {z['mario_row_bottom'][i]} greedy {SHORT[g[p]]} "
              f"C1 {h0[p]:.2f} -> R+A+B push {0.35 * h0[p]:+.2f}")
