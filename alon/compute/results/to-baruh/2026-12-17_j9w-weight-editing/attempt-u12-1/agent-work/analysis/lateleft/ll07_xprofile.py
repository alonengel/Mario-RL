"""x profile of live units: max (and q99) pre-activation per zone over calls 0-3 (all valid rows), plus the median on
step-2 greedy-left rows per late zone. Prints live units whose late-zone values exceed their early (x < 898) maximum.
Usage: python work/analysis/lateleft/ll07_xprofile.py [unit,unit,...]"""
import sys
import numpy as np
from lllib import load

Z = [("start", 0, 200), ("G1", 200, 340), ("p1-2", 340, 600), ("p2top", 600, 640), ("gap23", 640, 736),
     ("gap34", 736, 898), ("p4", 898, 950), ("p4dsc", 950, 990), ("pit1", 990, 1140), ("block", 1140, 1290),
     ("pit2", 1290, 1440), ("gpair", 1440, 1560), ("far", 1560, 5000)]
X, P, GL = [], [], []
for call in (0, 1, 2, 3):
    d = load(call)
    x = d["tr"]["x_before"][d["rows"]]
    X.append(x)
    P.append(d["pre"])
    g = d["q2"].argmax(1)
    GL.append((g >= 6) & (g <= 9) & ~d["tr"]["random"][d["rows"]])
X, P, GL = np.concatenate(X), np.concatenate(P), np.concatenate(GL)
zi = np.full(len(X), -1)
for i, (_, lo, hi) in enumerate(Z):
    zi[(X >= lo) & (X < hi)] = i
live = np.flatnonzero((P > 0).mean(0) > 0.001)
print(f"rows {len(X)}, live units (active in > 0.1% of rows): {len(live)}")
early = X < 898
emax = P[early].max(0)
eq999 = np.quantile(P[early], 0.999, axis=0)
sel = [int(u) for u in sys.argv[1].split(",")] if len(sys.argv) > 1 else None
print(f"{'unit':>4s} {'emax':>6s} {'e999':>6s} | " + " ".join(f"{n:>6s}" for n, _, _ in Z) + "   (zone max)")
for u in (sel if sel else live):
    zm = [P[zi == i, u].max() if (zi == i).any() else np.nan for i in range(len(Z))]
    if sel is None and max(zm[6:]) <= emax[u]:
        continue
    print(f"{u:4d} {emax[u]:6.1f} {eq999[u]:6.1f} | " + " ".join(f"{v:6.1f}" for v in zm))
    gm = [np.median(P[(zi == i) & GL, u]) if ((zi == i) & GL).any() else np.nan for i in range(len(Z))]
    print(f"{'':4s} {'':6s} {'':6s} | " + " ".join(f"{v:6.1f}" for v in gm) + "   (median on greedy-left rows)")
