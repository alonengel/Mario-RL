"""Position-window selectivity: target = Mario on the ground with A released at x XLO-XHI in the post-pit-2 zone
(the pair is then 30-70 px ahead at full speed). For every live unit: the share of target rows above the unit's maximum
over (a) all ground rows with A released elsewhere ('CJ'), (b) all air rows elsewhere, (c) everything elsewhere;
plus the margins.
Usage: python work/analysis/pairs/a16_window_units.py [XLO XHI]"""
import sys
import numpy as np
from pairrows import pair_rows

XLO = int(sys.argv[1]) if len(sys.argv) > 1 else 1470
XHI = int(sys.argv[2]) if len(sys.argv) > 2 else 1504
P = [pair_rows(c, with_goombas=False) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
pre, x, gnd, aheld = cat("pre"), cat("x"), cat("gnd"), cat("aheld")
tgt = (x >= XLO) & (x <= XHI) & gnd & (aheld == 0)
else_ = (x < 1424) | (x > 1545)
cj = else_ & gnd & (aheld == 0)
air = else_ & ~gnd
print(f"targets {tgt.sum()}, elsewhere: can-jump ground {cj.sum()}, air {air.sum()}, all {else_.sum()}")
live = np.flatnonzero((pre > 0).any(0))
res = []
for u in live:
    t = pre[tgt, u]
    mcj, mair, mall = pre[cj, u].max(), pre[air, u].max(), pre[else_, u].max()
    res.append((u, (t > mcj).mean(), (t > mair).mean(), (t > mall).mean(), np.median(t), mcj, mair, mall))
res.sort(key=lambda r: (-r[1], -r[3]))
print(" unit | tgt>maxCJ tgt>maxAIR tgt>maxALL | tgt med | maxCJ maxAIR maxALL")
for r in res[:15]:
    print(f" {r[0]:4d} | {r[1]:8.2f} {r[2]:9.2f} {r[3]:10.2f} | {r[4]:7.2f} | {r[5]:6.2f} {r[6]:6.2f} {r[7]:6.2f}")
