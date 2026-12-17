"""Units that are high both at the post-pit-2 pair take-off window and at the first-Goomba (G1) take-off, and low
elsewhere: such a unit could carry a 'jump now' push that is harmless at G1 (the network already jumps there).
TGT  = PAIR zone, ground, A released, dc1 28-52.
G1T  = x 236-258, ground, A released (G1 take-off area).
OUT2 = all rows outside x 1424-1545 and outside x 200-330.
Usage: python work/analysis/pairs/a13_shared.py"""
import numpy as np
from pairrows import pair_rows

P = [pair_rows(c, zone_only=True) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
pre, zone, gnd, aheld, dc1, x = cat("pre"), cat("zone"), cat("gnd"), cat("aheld"), cat("dc1"), cat("x")
tgt = (zone == "PAIR") & gnd & (aheld == 0) & (dc1 >= 28) & (dc1 <= 52)
g1t = (x >= 236) & (x <= 258) & gnd & (aheld == 0)
out2 = ((x < 1424) | (x > 1545)) & ((x < 200) | (x > 330))
print(f"TGT {tgt.sum()}  G1T {g1t.sum()}  OUT2 {out2.sum()}")
live = np.flatnonzero((pre > 0).any(0))
res = []
for u in live:
    mx = pre[out2, u].max()
    p999 = np.percentile(pre[out2, u], 99.9)
    res.append((u, mx, p999, (pre[tgt, u] > mx).mean(), (pre[tgt, u] > p999).mean(), (pre[g1t, u] > p999).mean(),
                np.median(pre[tgt, u]), np.median(pre[g1t, u])))
res.sort(key=lambda r: -r[4])
print(" unit | OUT2 max p99.9 | TGT>max TGT>p99.9 G1T>p99.9 | med TGT med G1T")
for r in res[:15]:
    print(f" {r[0]:4d} | {r[1]:7.2f} {r[2]:6.2f} | {r[3]:7.2f} {r[4]:8.2f} {r[5]:8.2f} | {r[6]:7.2f} {r[7]:7.2f}")
