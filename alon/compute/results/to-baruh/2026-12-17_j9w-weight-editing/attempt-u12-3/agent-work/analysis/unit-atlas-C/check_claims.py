"""Small checks of claims used in ATLAS.md."""
import numpy as np

from alib import UNITS, load_all

d = load_all()
h, stuck, scr = d["h"], d["stuck"], d["scr_col"]
print("stuck rows", stuck.sum(), "with scr col < 14:", (stuck & (scr < 14)).sum())
for u in [471, 79, 170, 389, 92, 310, 343, 227, 429, 15, 89, 213, 411]:
    a = h[stuck, u] > 0
    print(u, "active in stuck rows:", int(a.sum()), "max there %.2f" % h[stuck, u].max())
for u in [129, 335, 349, 367]:
    print(u, "stuck: frac active %.4f mean %.2f" % ((h[stuck, u] > 0).mean(), h[stuck, u].mean()))
