"""Which trained units see the Koopa, and at what distance? Ground rows (feet 70-74 / on_ground) in the Koopa zone
(x 1560-1700) of all far games (calls 0, 2, 4, 5) with the Koopa detected. Per live unit: median pre per dK bin
(0-30, 30-50, 50-70, 70-90, 90-130) and 'rise' = median(dK 30-90) - median(dK 90-130). Also the max over all protected
rows (try4 take-offs + k1-k3 holds, calls 0-5) and over the Koopa-zone take-offs of the passing games (dK 60-90).
Usage: python work/analysis/koopa/ko11_koopa_units.py > work/analysis/koopa/out_ko11_koopa_units.txt
"""
import numpy as np
from kolib import HERE

S = dict(np.load(HERE / "sets.npz"))
pre = S["pre"].astype(np.float64)
live = np.flatnonzero((pre > 0).mean(0) > 0.001)
live = np.array([u for u in live if u not in (0, 1, 2, 4, 5, 6, 7, 10, 11, 12, 13)])
g = S["ground"].astype(bool) & (S["x"] >= 1560) & (S["x"] < 1700) & (S["dK"] > 0) & (S["dK"] <= 130)
dK = S["dK"]
bins = [(0, 30), (30, 50), (50, 70), (70, 90), (90, 130)]
cnt = [int((g & (dK > a) & (dK <= b)).sum()) for a, b in bins]
print(f"ground rows with the Koopa ahead: {g.sum()}; per dK bin {bins}: {cnt}")
P = S["TOFF"].astype(bool) | S["K13"].astype(bool)
kz_toff = S["TOFF"].astype(bool) & (S["x"] >= 1560) & (S["x"] < 1700) & (dK > 60) & (dK <= 90)
print(f"Koopa-zone take-offs at dK 60-90: {kz_toff.sum()} rows")
res = []
for u in live:
    v = pre[:, u]
    med = [np.median(v[g & (dK > a) & (dK <= b)]) for a, b in bins]
    mid = np.median(v[g & (dK > 30) & (dK <= 90)])
    res.append((mid - med[-1], u, med, v[P].max(), v[kz_toff].max(), np.quantile(v[g & (dK > 30) & (dK <= 90)], 0.9)))
res.sort(reverse=True)
print("\nunit  rise | median pre per dK bin 0-30 30-50 50-70 70-90 90-130 | q90(30-90) | max protected (all) | "
      "max Koopa-zone take-off")
for r, u, med, mp, mk, q90 in res[:20]:
    print(f"{u:4d} {r:+6.1f} | " + " ".join(f"{m:+6.1f}" for m in med) + f" | {q90:+6.1f} | {mp:+6.1f} | {mk:+6.1f}")
for u in (122, 129, 93, 26, 159, 382):
    r = [x for x in res if x[1] == u][0]
    print(f"unit {u}: rise {r[0]:+.1f}; medians " + " ".join(f"{m:+.1f}" for m in r[2]) +
          f"; q90(30-90) {r[5]:+.1f}; max protected {r[3]:+.1f}; max Koopa-zone take-off {r[4]:+.1f}")
