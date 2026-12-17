"""Approach to pits 1 (x1104) and 2 (x1376): row-5/6 feature values vs distance to the pit edge."""
import numpy as np
from deteval import data

np.set_printoptions(precision=1, suppress=True, linewidth=220)
d = data()
F = d["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
x, sx, ep = d["x_before"], d["sx"], d["episode"]
ACT = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
pitd = np.full(len(x), 9999)
for px in (2448, 1376, 1104):
    dd = px - (x + 13)
    pitd = np.where(dd >= -16, dd, pitd)
bins = [(-16, 0), (1, 20), (21, 40), (41, 60), (61, 90), (91, 140), (141, 250)]
groups = [(lo, hi, (pitd >= lo) & (pitd <= hi) & (x > 950) & (sx >= 60)) for lo, hi in bins]
for lo, hi, m in groups:
    print(f"pit dist {lo:4d}..{hi:4d}: n={m.sum()} eps={np.unique(ep[m]).tolist()}")
for c in ACT:
    print(f"\nch{c:2d} row 5 | row 6, mean per pit-distance bin")
    for lo, hi, m in groups:
        if m.sum() == 0:
            continue
        A = F[m, c].mean(0)
        print(f"   {lo:4d}..{hi:4d}: " + " ".join(f"{v:4.1f}" for v in A[5]) + " | " + " ".join(f"{v:4.1f}" for v in A[6]))
