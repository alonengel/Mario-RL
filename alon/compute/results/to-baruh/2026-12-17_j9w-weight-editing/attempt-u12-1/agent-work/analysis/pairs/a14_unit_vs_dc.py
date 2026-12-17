"""Response of a unit to a ground Goomba ahead, in every zone: mean / max pre-activation by first-Goomba centre distance
(dc1, detected) for Mario on the ground and in the air, zones G1 (x 200-330), G34 (740-900), PAIR (1424-1545),
LATE (>1545) and OTHER. Rows with no Goomba ahead are listed as 'none'.
Usage: python work/analysis/pairs/a14_unit_vs_dc.py UNIT [UNIT ...]"""
import sys
import numpy as np
from pairrows import pair_rows

units = [int(u) for u in sys.argv[1:]]
P = [pair_rows(c, zone_only=False) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
pre, zone, gnd, dc1, x, aheld = cat("pre"), cat("zone"), cat("gnd"), cat("dc1"), cat("x"), cat("aheld")
zone = zone.copy()
zone[(x > 1545)] = "LATE"
np.savez_compressed(__import__("pairlib").HERE / "dc_all.npz", dc1=dc1, dc2=cat("dc2"), x=x, gnd=gnd, zone=zone.astype(str))
bins = [(-12, 15), (15, 28), (28, 40), (40, 52), (52, 70), (70, 100), (100, 140)]
for u in units:
    print(f"=== unit {u}: mean pre (n) by dc1 bin; ground | air")
    for zn in ["G1", "G34", "PAIR", "LATE", "OTHER"]:
        for gname, gm in (("gnd", gnd), ("air", ~gnd)):
            m = (zone == zn) & gm
            cells = []
            for a, b in bins:
                k = m & (dc1 >= a) & (dc1 < b)
                cells.append(f"{pre[k, u].mean():6.1f}({k.sum():3d})" if k.any() else "     -     ")
            k = m & np.isnan(dc1)
            cells.append(f"{pre[k, u].mean():6.1f}({k.sum():4d})" if k.any() else "      -      ")
            print(f"  {zn:5s} {gname} " + " ".join(cells))
    print("  bins: " + " ".join(f"[{a},{b})" for a, b in bins) + " none")
