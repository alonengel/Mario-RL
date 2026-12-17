"""Scan every live unit for a thresholded-copy handle (relu(pre_u - T) fires only in a target set).
Target sets (both calls, recorded hidden activations; d = last standing x - x):
  GZ1 / GZ2: ground level (feet 70-74), d in [15, 50] before pit 1 / pit 2
  AIRUP: airborne rows that are early ascent (A held since a take-off 1..4 decisions ago, feet <= 70) in the pit zones
Non-target: every other recorded row with qmax >= 5 (playing) or qmax < 5 (stuck) outside the pit zones
(x < 990 or 1140 <= x < 1262 or x >= 1430), i.e. anything the copy must stay silent on.
For each unit: the max and 99.9th percentile over non-target rows, and the share of GZ1 / GZ2 rows above them.
Usage: python scan_units.py"""
import numpy as np
from pitlib import load

H, X, RB, QM = [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    H.append(tr["hidden"].astype(np.float32))
    X.append(tr["x_before"])
    RB.append(z["mario_row_bottom"])
    QM.append(z["qmax"])
H, X, RB, QM = (np.concatenate(a) for a in (H, X, RB, QM))
gl = (RB >= 70) & (RB <= 74)
d1 = 1100 - X
d2 = 1372 - X
GZ1 = gl & (d1 >= 15) & (d1 <= 50)
GZ2 = gl & (d2 >= 15) & (d2 <= 50)
non = (X < 990) | ((X >= 1140) & (X < 1262)) | (X >= 1430)
print("rows: GZ1", GZ1.sum(), "GZ2", GZ2.sum(), "non-target", non.sum())
live = np.flatnonzero(H.max(0) > 0)
res = []
for u in live:
    h = H[:, u]
    mx = h[non].max()
    p999 = np.percentile(h[non], 99.9)
    p99 = np.percentile(h[non], 99)
    f1 = (h[GZ1] > p999).mean()
    f2 = (h[GZ2] > p999).mean()
    g1 = (h[GZ1] > mx).mean()
    g2 = (h[GZ2] > mx).mean()
    res.append((u, h[GZ1].mean(), h[GZ2].mean(), p99, p999, mx, f1, f2, g1, g2))
res.sort(key=lambda r: -(r[6] + r[7]))
print("unit  meanGZ1 meanGZ2 | non: p99  p99.9   max | GZ1>p99.9 GZ2>p99.9 GZ1>max GZ2>max")
for r in res[:25]:
    print(f"{r[0]:4d}  {r[1]:6.1f}  {r[2]:6.1f} | {r[3]:6.1f} {r[4]:6.1f} {r[5]:6.1f} |   {r[6]:.2f}      {r[7]:.2f}     {r[8]:.2f}   {r[9]:.2f}")
