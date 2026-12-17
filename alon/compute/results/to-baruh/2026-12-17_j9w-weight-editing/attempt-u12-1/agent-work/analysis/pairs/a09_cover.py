"""Selectivity statistics of every live unit for the take-off window of the post-pit-2 pair.
TGT  = PAIR zone (x 1424-1545), on the ground, A released in the previous decision, first Goomba centre 28-52 px ahead.
NEAR = same but dc1 in (52, 75] (one decision too early: brick bonk risk).
AIR  = PAIR zone rows in the air (F2 risk).
OUT  = every valid row of calls 0-3 outside x 1424-1545.
For each unit: OUT max and p99.9, fraction of TGT rows above OUT max / above OUT p99.9 / above OUT p99.99,
and the counts of NEAR and AIR rows above OUT max.
Usage: python work/analysis/pairs/a09_cover.py [DLO DHI]"""
import sys
import numpy as np
from pairrows import pair_rows

DLO = float(sys.argv[1]) if len(sys.argv) > 1 else 28
DHI = float(sys.argv[2]) if len(sys.argv) > 2 else 52
P = [pair_rows(c, zone_only=True) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
pre = cat("pre")
zone, gnd, aheld, dc1, x = cat("zone"), cat("gnd"), cat("aheld"), cat("dc1"), cat("x")
tgt = (zone == "PAIR") & gnd & (aheld == 0) & (dc1 >= DLO) & (dc1 <= DHI)
near = (zone == "PAIR") & gnd & (dc1 > DHI) & (dc1 <= 75)
air = (zone == "PAIR") & ~gnd
out = (x < 1424) | (x > 1545)
print(f"TGT {tgt.sum()}  NEAR {near.sum()}  AIR {air.sum()}  OUT {out.sum()}")
live = np.flatnonzero((pre > 0).any(0))
res = []
for u in live:
    e = pre[out, u]
    mx, p999, p9999 = e.max(), np.percentile(e, 99.9), np.percentile(e, 99.99)
    t = pre[tgt, u]
    res.append((u, mx, p999, p9999, (t > mx).mean(), (t > p999).mean(), (t > p9999).mean(),
                int((pre[near, u] > mx).sum()), int((pre[air, u] > mx).sum()), np.median(t)))
res.sort(key=lambda r: (-r[5], -r[4]))
print(" unit | OUT max  p99.9  p99.99 | TGT>max >p99.9 >p99.99 | NEAR>max AIR>max | TGT median")
for r in res[:20]:
    print(f" {r[0]:4d} | {r[1]:7.2f} {r[2]:6.2f} {r[3]:7.2f} | {r[4]:7.2f} {r[5]:6.2f} {r[6]:7.2f} | {r[7]:8d} {r[8]:7d} | {r[9]:7.2f}")
