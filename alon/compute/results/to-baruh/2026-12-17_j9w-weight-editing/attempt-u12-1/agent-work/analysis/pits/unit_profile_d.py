"""Activation of chosen hidden units vs d = last standing x - x (pit 1: 1100, pit 2: 1372), at ground level (feet
70-74) and in the air (feet <= 69), both calls, plus the 90th/99th percentile and max of the unit in playing rows
elsewhere (x < 960, 1150 <= x < 1250, x >= 1440), split by ground level / air.
Usage: python unit_profile_d.py U [U ...]"""
import sys
import numpy as np
from pitlib import load

units = [int(a) for a in sys.argv[1:]]
H, X, RB, QM = [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    H.append(tr["hidden"][:, units].astype(np.float32))
    X.append(tr["x_before"])
    RB.append(z["mario_row_bottom"])
    QM.append(z["qmax"])
H, X, RB, QM = (np.concatenate(a) for a in (H, X, RB, QM))
gl = (RB >= 70) & (RB <= 74)
air = (RB >= 0) & (RB <= 69)
els = (QM >= 5) & ((X < 960) | ((X >= 1150) & (X < 1250)) | (X >= 1440))
bins = [(-30, 0), (0, 12), (12, 24), (24, 36), (36, 48), (48, 60), (60, 72), (72, 84), (84, 96), (96, 108), (108, 132)]
for k, u in enumerate(units):
    h = H[:, k]
    print(f"\n=== unit {u}: elsewhere ground mean {h[els & gl].mean():.1f} p90 {np.percentile(h[els & gl], 90):.1f} "
          f"p99 {np.percentile(h[els & gl], 99):.1f} max {h[els & gl].max():.1f} | air mean {h[els & air].mean():.1f} "
          f"p90 {np.percentile(h[els & air], 90):.1f} p99 {np.percentile(h[els & air], 99):.1f} max {h[els & air].max():.1f}")
    for name, last in (("pit1", 1100), ("pit2", 1372)):
        d = last - X
        line_g, line_a = [], []
        for lo, hi in bins:
            mg = gl & (d >= lo) & (d < hi)
            ma = air & (d >= lo) & (d < hi)
            line_g.append(f"{h[mg].mean():5.1f}({mg.sum():2d})" if mg.sum() else "   -    ")
            line_a.append(f"{h[ma].mean():5.1f}({ma.sum():2d})" if ma.sum() else "   -    ")
        print(f"  {name} d bins: " + " ".join(f"{lo:>4d}..{hi:<4d}" for lo, hi in bins))
        print(f"   ground       " + " ".join(f"{s:>10s}" for s in line_g))
        print(f"   air          " + " ".join(f"{s:>10s}" for s in line_a))
