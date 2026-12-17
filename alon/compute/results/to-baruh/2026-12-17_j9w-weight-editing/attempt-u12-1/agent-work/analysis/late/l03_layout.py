"""Exact level-x extents of ground, pits, blocks and pipes beyond x 850 from the late panorama.
For each picture-row band, a level-x column is 'solid' if its mean |value - sky| over the band is large.
Prints runs (level x from-to, in screen px) per band, and the row profile of each run.
Usage: python work/analysis/late/l03_layout.py"""
import numpy as np
from latelib import late_panorama, R0

SKY = 137
p = late_panorama()
g = p.g
L = g.shape[1]
x0, x1 = 850, L - 2
print("columns with data up to", x1)


def runs(mask, xs):
    out = []
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append((xs[i], xs[j]))
            i = j + 1
        else:
            i += 1
    return out


xs = np.arange(x0, x1)
dev = np.abs(g[:, x0:x1] - SKY)  # (72, n)
# per picture row, which rows are not sky
for name, (ra, rb), thr in (("ground rows 76-83", (76, 84), 25), ("mid blocks rows 51-56", (51, 57), 25),
                            ("high blocks rows 28-33", (28, 34), 25), ("pipe/stairs rows 60-70", (60, 71), 25)):
    d = dev[ra - R0:rb - R0].mean(0)
    rr = runs(d > thr, xs)
    print(f"{name}: " + ", ".join(f"{a}-{b}" for a, b in rr if b - a >= 3))

# vertical extent of each solid run in the block bands
for ra, rb in ((51, 57), (28, 34)):
    d = dev[ra - R0:rb - R0].mean(0)
    for a, b in runs(d > 25, xs):
        if b - a < 3:
            continue
        col = dev[:, a - x0:b - x0 + 1].mean(1)
        rows = np.flatnonzero(col > 25) + R0
        print(f"  block run {a}-{b}: rows {rows.min()}-{rows.max()} mean grey {g[ra - R0:rb - R0, a - x0:b - x0 + 1].mean():.0f}")
