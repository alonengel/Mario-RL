"""Sum of a hand-picked group of hidden units: how well does it mark a situation? (baseline trace)"""
import sys

import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
L = labels(t)
h = t["hidden"]
stuck = np.isin(t["episode"], [17, 19]) & (t["step"] > 300)
ok = L["ok"] & ~stuck
cls = {
    "ground": ok & L["below"] & (L["drow"] == 0),
    "rise": ok & (L["drow"] < 0),
    "fall_air": ok & (L["drow"] > 0) & ~L["below"],
    "fall_land": ok & (L["drow"] > 0) & L["below"],
    "air_same": ok & ~L["below"] & (L["drow"] == 0),
}
groups = {
    "rising A": [318, 277, 469, 289, 402, 263, 503, 189, 254],
    "rising B (+158, 95, 232, 286)": [318, 277, 469, 289, 402, 263, 503, 189, 254, 158, 95, 232, 286],
    "ground gates": [38, 482, 280, 256, 288, 155, 99, 45, 403, 224, 499, 511],
}
P = [1, 5, 25, 50, 75, 95, 99]
for name, g in groups.items():
    s = h[:, g].sum(1)
    print(name, g)
    for k, m in cls.items():
        print(f"   {k:10s} n={m.sum():5d} pct{P} {np.percentile(s[m], P)}  frac>1: {np.mean(s[m] > 1):.3f} frac>3: {np.mean(s[m] > 3):.3f}")
