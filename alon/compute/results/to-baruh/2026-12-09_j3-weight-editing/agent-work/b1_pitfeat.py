"""Which frozen conv features respond to a pit ahead of Mario? Statistics on the baseline trace.

D = distance in screen pixels from Mario's x to the left edge of the pit (pit 1: 1104, pit 2: 1376).
For each conv feature (channel, row, col): mean activation in a D range at both pits, compared with
its activation everywhere else in the recorded games.
usage: b1_pitfeat.py DLO DHI
"""
import sys

import numpy as np

np.set_printoptions(linewidth=250, precision=2, suppress=True)
dlo, dhi = int(sys.argv[1]), int(sys.argv[2])
t = np.load("log/calls/000/trace.npz")
z = np.load("work/feat_000.npz")
F, valid = z["feat"].astype(np.float32), z["valid"]
x = t["x_before"]
PITS = (1104, 1376)


def rng(p, lo, hi):
    return valid & (p - x >= lo) & (p - x <= hi)


in1, in2 = rng(1104, dlo, dhi), rng(1376, dlo, dhi)
near_any = np.zeros(len(x), bool)
for p in PITS:
    near_any |= rng(p, -60, 150)          # anything from which a pit is on screen
out = valid & ~near_any
print(f"D in [{dlo},{dhi}]: pit1 rows {in1.sum()}, pit2 rows {in2.sum()}, rows with no pit on screen {out.sum()}")
m1, m2 = F[in1].mean(0), F[in2].mean(0)
lo1, lo2 = np.percentile(F[in1], 10, axis=0), np.percentile(F[in2], 10, axis=0)
o99 = np.percentile(F[out], 99, axis=0)
omax = F[out].max(0)
omean = F[out].mean(0)
score = np.minimum(lo1, lo2) - o99
order = np.argsort(-score)[:30]
print("feature (ch,row,col)   mean pit1  pit2 | 10th pct pit1 pit2 | elsewhere mean  99th pct  max")
for f in order:
    c, r, cc = f // 49, (f % 49) // 7, f % 7
    print(f"{f:5d} ({c:2d},{r},{cc})        {m1[f]:6.2f} {m2[f]:6.2f} |    {lo1[f]:6.2f} {lo2[f]:6.2f} |   {omean[f]:6.3f} {o99[f]:6.2f} {omax[f]:6.2f}")
