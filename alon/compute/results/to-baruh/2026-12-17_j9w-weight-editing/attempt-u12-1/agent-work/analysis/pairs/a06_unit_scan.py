"""Which hidden units respond when the Goomba pair approaches Mario on the ground (post-pit-2 zone)?
Target rows: zone PAIR (x 1424-1545) of calls 0-3, Mario on the ground with A released (can jump), first Goomba centre
distance dc1 in [DLO, DHI]. Compared with: (a) all rows outside x 1424-1545; (b) PAIR rows in the air; (c) PAIR ground
rows with the pair farther than DHI.
For every live unit: pre-activation quantiles on the targets, the maximum elsewhere, and how many elsewhere rows exceed
the target's 25th percentile.
Usage: python work/analysis/pairs/a06_unit_scan.py [DLO DHI]"""
import sys
import numpy as np
from pairrows import pair_rows

DLO = float(sys.argv[1]) if len(sys.argv) > 1 else 25
DHI = float(sys.argv[2]) if len(sys.argv) > 2 else 60
P = [pair_rows(c, zone_only=True) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
pre = cat("pre")
zone, gnd, aheld, dc1, x = cat("zone"), cat("gnd"), cat("aheld"), cat("dc1"), cat("x")
call = np.concatenate([np.full(len(p["x"]), c) for c, p in enumerate(P)])
tgt = (zone == "PAIR") & gnd & (aheld == 0) & (dc1 >= DLO) & (dc1 <= DHI)
air = (zone == "PAIR") & ~gnd
far = (zone == "PAIR") & gnd & (dc1 > DHI)
out = (x < 1424) | (x > 1545)
live = np.flatnonzero((pre > 0).any(0))
print(f"targets {tgt.sum()} (per call {[int((tgt & (call == c)).sum()) for c in range(4)]}), PAIR air {air.sum()}, "
      f"PAIR far {far.sum()}, outside {out.sum()}; live units {len(live)}")
rows = []
for u in live:
    t = pre[tgt, u]
    e = pre[out, u]
    q25 = np.percentile(t, 25)
    rows.append((u, t.min(), q25, np.median(t), t.max(), e.max(), np.percentile(e, 99.9), int((e > q25).sum()),
                 np.median(pre[air, u]), pre[air, u].max(), np.median(pre[far, u]) if far.any() else np.nan))
rows.sort(key=lambda r: -(r[1] - r[5]) / (abs(r[3]) + 1))
print("unit | target min q25 med max | outside max p99.9 n>q25 | PAIR-air med max | PAIR-far med")
for r in rows[:25]:
    print(f"{r[0]:4d} | {r[1]:7.2f} {r[2]:7.2f} {r[3]:7.2f} {r[4]:7.2f} | {r[5]:7.2f} {r[6]:7.2f} {r[7]:6d} | "
          f"{r[8]:7.2f} {r[9]:7.2f} | {r[10]:7.2f}")
print("... sorted by n outside rows above the target q25:")
rows.sort(key=lambda r: r[7])
for r in rows[:25]:
    print(f"{r[0]:4d} | {r[1]:7.2f} {r[2]:7.2f} {r[3]:7.2f} {r[4]:7.2f} | {r[5]:7.2f} {r[6]:7.2f} {r[7]:6d} | "
          f"{r[8]:7.2f} {r[9]:7.2f} | {r[10]:7.2f}")
