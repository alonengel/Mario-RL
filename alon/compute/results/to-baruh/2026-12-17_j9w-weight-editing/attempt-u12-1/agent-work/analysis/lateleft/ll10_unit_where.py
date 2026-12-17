"""Where is a unit's pre-activation above T? Histogram by 20-px x bins over calls 0-3, split ground/air, and the
number of those rows that are step-2 greedy-left (non-random). Also the per-zone max.
Usage: python work/analysis/lateleft/ll10_unit_where.py UNIT T"""
import sys
import numpy as np
from lllib import load, LEFT, ZONES, zone_of

u, T = int(sys.argv[1]), float(sys.argv[2])
X, P, GL, AIR, C = [], [], [], [], []
for call in (0, 1, 2, 3):
    d = load(call)
    rows = d["rows"]
    X.append(d["tr"]["x_before"][rows])
    P.append(d["pre"][:, u])
    g = d["q2"].argmax(1)
    GL.append(np.isin(g, LEFT) & ~d["tr"]["random"][rows])
    AIR.append(d["z"]["airborne"][rows].astype(bool))
    C.append(np.full(len(rows), call))
X, P, GL, AIR, C = map(np.concatenate, (X, P, GL, AIR, C))
print(f"unit {u}, T {T}: rows above T: {int((P > T).sum())} of {len(P)}")
zi = zone_of(X)
for i, (zn, lo, hi) in enumerate(ZONES):
    m = zi == i
    if m.any():
        a = m & (P > T)
        print(f"  {zn:8s} rows {int(m.sum()):6d} max {P[m].max():6.1f} q99 {np.quantile(P[m], 0.99):6.1f} above T {int(a.sum()):5d}"
              f" (air {int((a & AIR).sum())}, greedy-left {int((a & GL).sum())}) | by call "
              + " ".join(f"{int((a & (C == c)).sum())}" for c in range(4)))
print("20-px bins with rows above T (x: n_above / n_rows, greedy-left above):")
bins = np.arange(0, 2000, 20)
line = []
for b in bins:
    m = (X >= b) & (X < b + 20)
    a = m & (P > T)
    if a.any():
        line.append(f"{b}:{int(a.sum())}/{int(m.sum())},{int((a & GL).sum())}")
print("  " + "  ".join(line))
