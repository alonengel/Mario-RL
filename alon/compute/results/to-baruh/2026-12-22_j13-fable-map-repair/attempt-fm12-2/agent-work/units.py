"""Which hidden units tell rising / falling / ground apart? (statistics on the baseline trace)"""
import sys

import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(sys.argv[1] if len(sys.argv) > 1 else 0)
w = dict(np.load("base.npz"))
W8 = w["8.weight"]
L = labels(t)
h = t["hidden"]
ok = L["ok"]
cls = {
    "ground": ok & L["below"] & (L["drow"] == 0),
    "rise": ok & (L["drow"] < 0),
    "fall_air": ok & (L["drow"] > 0) & ~L["below"],
    "fall_land": ok & (L["drow"] > 0) & L["below"],
    "air_same": ok & ~L["below"] & (L["drow"] == 0),
}
names = list(cls)
means = np.stack([h[cls[k]].mean(0) for k in names], 1)  # (512, 5)
frac = np.stack([(h[cls[k]] > 0).mean(0) for k in names], 1)
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
dA = W8[A].mean(0) - W8[N].mean(0)  # how much the unit favours pressing A
active = np.flatnonzero(h.max(0) > 0.5)
print("units ever active > 0.5:", len(active))
print("classes:", names, [int(cls[k].sum()) for k in names])


def top(score, title, k=14):
    print(title)
    for u in np.argsort(-score)[:k]:
        print(f"  unit {u:3d} score {score[u]:6.2f} means {means[u]} frac_on {frac[u]} dA {dA[u]:+.3f} W8 {W8[:, u]}")


# selectivity: mean in class minus the largest mean in the other classes
fall = np.minimum(means[:, 2], means[:, 3])
top(means[:, 2] - np.max(means[:, [0, 1, 4]], 1), "FALLING in air (vs ground, rise, air_same):")
top(fall - np.max(means[:, [0, 1, 4]], 1), "FALLING incl. landing (vs ground, rise, air_same):")
top(means[:, 1] - np.max(means[:, [0, 2, 3, 4]], 1), "RISING (vs all others):")
top(means[:, 0] - np.max(means[:, [1, 2, 4]], 1), "GROUND (vs rise, fall_air, air_same):")
