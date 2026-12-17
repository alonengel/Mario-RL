"""Units whose pre-activation follows the distance of the approaching pair (post-pit-2 zone, Mario on the ground).
For each live unit: Spearman correlation with dc1 over PAIR ground rows (dc1 15-115), mean pre-activation in dc1 bins,
and for comparison the unit's p99 / max over all rows outside x 1424-1545.
Usage: python work/analysis/pairs/a12_dc_units.py"""
import numpy as np
from pairrows import pair_rows

P = [pair_rows(c, zone_only=True) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
pre, zone, gnd, dc1, x = cat("pre"), cat("zone"), cat("gnd"), cat("dc1"), cat("x")
m = (zone == "PAIR") & gnd & (dc1 >= 15) & (dc1 <= 115)
out = (x < 1424) | (x > 1545)
print(f"PAIR ground rows with a Goomba ahead: {m.sum()}")


def rank(v):
    r = np.empty(len(v))
    r[np.argsort(v)] = np.arange(len(v))
    return r


bins = [(15, 28), (28, 40), (40, 52), (52, 65), (65, 80), (80, 95), (95, 115)]
live = np.flatnonzero((pre > 0).any(0))
rows = []
for u in live:
    v = pre[m, u]
    rho = np.corrcoef(rank(v), rank(dc1[m]))[0, 1]
    means = [pre[m & (dc1 >= a) & (dc1 < b), u].mean() for a, b in bins]
    rows.append((u, rho, means, np.percentile(pre[out, u], 99), pre[out, u].max()))
rows.sort(key=lambda r: r[1])
print("unit  rho  | mean pre in dc1 bins " + " ".join(f"{a}-{b}" for a, b in bins) + " | OUT p99 max")
for r in rows[:18] + [None] + rows[-8:]:
    if r is None:
        print("...")
        continue
    print(f"{r[0]:4d} {r[1]:+5.2f} | " + " ".join(f"{v:6.1f}" for v in r[2]) + f" | {r[3]:6.1f} {r[4]:6.1f}")
