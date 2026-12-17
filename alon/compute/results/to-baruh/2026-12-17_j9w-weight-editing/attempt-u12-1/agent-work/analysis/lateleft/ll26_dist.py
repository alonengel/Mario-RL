"""Activation distributions of the handle units in the two regions (x < 950 and x >= 950; also x < 898 and the
pipe-4 crossing 898-990), per call: rows, q50, q99, max of the source unit's pre-activation, and the number of rows
where the thresholded copy would be active (pre > T).
Usage: python work/analysis/lateleft/ll26_dist.py"""
import numpy as np
from lllib import load

HANDLES = [(37, 16.5, "EDGE (step-2 unit 2)"), (170, 47.0, "BLK (cand unit 3)"), (230, 31.0, "TALL (cand unit 4)"),
           (389, 47.5, "389 alt. block")]
REG = [("x<898", 0, 898), ("898-950", 898, 950), ("950-990", 950, 990), ("990-1140", 990, 1140),
       ("1140-1440", 1140, 1440), ("1440-1560", 1440, 1560), (">=1560", 1560, 9999)]
data = {c: load(c) for c in (0, 1, 2, 3)}
for u, T, name in HANDLES:
    print(f"\nunit {u} (T {T}, {name})")
    print(f"  {'region':10s} " + " | ".join(f"call {c}: n / q50 / q99 / max / >T" for c in (0, 1, 2, 3)))
    for rn, lo, hi in REG:
        s = []
        for c in (0, 1, 2, 3):
            d = data[c]
            x = d["tr"]["x_before"][d["rows"]]
            v = d["pre"][(x >= lo) & (x < hi), u]
            if len(v):
                s.append(f"{len(v):5d} {np.median(v):5.1f} {np.quantile(v, 0.99):5.1f} {v.max():5.1f} {int((v > T).sum()):3d}")
            else:
                s.append(f"{0:5d} {'-':>5s} {'-':>5s} {'-':>5s} {0:3d}")
        print(f"  {rn:10s} " + " | ".join(s))
