"""Where does a unit fire? Mean activation and fraction > THR per x-bin, split by ground / ascending / descending,
plus the screen distance to the next tall obstacle.
Usage: python unit_map.py CALL UNIT [THR]"""
import sys
import numpy as np
from common import load, base, NAMES

call, u = int(sys.argv[1]), int(sys.argv[2])
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
res, tr, z = load(call)
H = tr["hidden"][:, u].astype(np.float32)
xb = tr["x_before"]
og = z["on_ground"].astype(bool)
dy = z["dy"]
asc = ~og & (dy < 0)
dsc = ~og & (dy > 0)
w = base()
W9 = w["9.weight"]
print(f"unit {u}: 9.weight column " + " ".join(f"{NAMES[a]}:{W9[a, u]:+.3f}" for a in range(12)) + f" | 7.bias {w['7.bias'][u]:+.3f}")
print(f"overall mean {H.mean():.2f}, frac>{thr}: {(H > thr).mean():.3f}, max {H.max():.1f}")
bins = [0, 100, 200, 300, 350, 400, 448, 500, 560, 594, 608, 640, 660, 680, 700, 715, 724, 768, 800, 830, 860, 880, 899, 944, 1000, 1100, 1300, 1600, 3200]
print("   x-bin        n   | ground: n mean frac | asc: n mean frac | desc: n mean frac | stuck(q<5) n mean")
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (xb >= lo) & (xb < hi)
    if not m.any():
        continue
    parts = []
    for s in (og, asc, dsc):
        mm = m & s
        parts.append(f"{int(mm.sum()):5d} {H[mm].mean() if mm.any() else 0:6.2f} {(H[mm] > thr).mean() if mm.any() else 0:4.2f}")
    st = m & (z["qmax"] < 5)
    print(f"  {lo:4d}-{hi:4d} {int(m.sum()):5d} | " + " | ".join(parts) + f" | {int(st.sum()):5d} {H[st].mean() if st.any() else 0:6.2f}")
