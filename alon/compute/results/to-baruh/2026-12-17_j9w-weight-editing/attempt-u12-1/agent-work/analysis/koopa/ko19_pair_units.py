"""Which trained units see the x-1800 Goomba pair, and at what distance? Ground rows (on_ground or feet 70-74) at x 1690-1800
of all far games (calls 0, 2, 4, 5) with a Goomba ahead (dG1, f05 / goomba.py). Per live unit: median pre per dG1 bin
(0-30, 30-50, 50-70, 70-90, 90-130); rise = median(dG1 30-70) - median(dG1 90-130); the max over all protected rows
(try4 take-offs + k1-k3 holds, calls 0-5). For comparison the same unit's median at the post-pit-2 pair (x 1440-1530,
ground) and at the first Goomba (x 200-330, ground).
Usage: python work/analysis/koopa/ko19_pair_units.py > work/analysis/koopa/out_ko19_pair_units.txt
"""
import numpy as np
from kolib import HERE

S = dict(np.load(HERE / "sets.npz"))
pre = S["pre"].astype(np.float64)
live = np.flatnonzero((pre > 0).mean(0) > 0.001)
live = np.array([u for u in live if u not in (0, 1, 2, 4, 5, 6, 7, 10, 11, 12, 13)])
gr = S["ground"].astype(bool)
g = gr & (S["x"] >= 1690) & (S["x"] < 1800) & (S["dG1"] > 0) & (S["dG1"] <= 130)
d = S["dG1"]
bins = [(0, 30), (30, 50), (50, 70), (70, 90), (90, 130)]
print(f"ground rows with a Goomba ahead at x 1690-1800: {g.sum()}; per dG1 bin {bins}: "
      f"{[int((g & (d > a) & (d <= b)).sum()) for a, b in bins]}")
P = S["TOFF"].astype(bool) | S["K13"].astype(bool)
pp = gr & (S["x"] >= 1440) & (S["x"] < 1530)
g1 = gr & (S["x"] >= 200) & (S["x"] < 330)
res = []
for u in live:
    v = pre[:, u]
    med = [np.median(v[g & (d > a) & (d <= b)]) if (g & (d > a) & (d <= b)).any() else np.nan for a, b in bins]
    mid = np.median(v[g & (d > 30) & (d <= 70)])
    res.append((mid - med[-1], u, med, v[P].max(), np.median(v[pp]), np.median(v[g1])))
res.sort(key=lambda r: -r[0] if np.isfinite(r[0]) else 0)
print("\nunit  rise | median pre per dG1 bin 0-30 30-50 50-70 70-90 90-130 | max protected | median post-pit-2 pair | "
      "median first Goomba (ground)")
for r, u, med, mp, mpp, mg1 in res[:15]:
    print(f"{u:4d} {r:+6.1f} | " + " ".join(f"{m:+6.1f}" for m in med) + f" | {mp:+6.1f} | {mpp:+6.1f} | {mg1:+6.1f}")
for u in (122, 129, 93, 26, 189):
    r = [x for x in res if x[1] == u][0]
    print(f"unit {u}: rise {r[0]:+.1f}; medians " + " ".join(f"{m:+.1f}" for m in r[2]) + f"; max protected {r[3]:+.1f}")
