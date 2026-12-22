"""The units that decide A vs no-A, and left vs right: where do they fire? (baseline statistics)"""
import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=240, precision=2, suppress=True)
res, t = load(0)
w = dict(np.load("base.npz"))
W8 = w["8.weight"]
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
names = list(cls)
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
dA = W8[A].mean(0) - W8[N].mean(0)
dL = W8[[6, 7, 8, 9]].mean(0) - W8[[1, 2, 3, 4]].mean(0)
means = np.stack([h[cls[k]].mean(0) for k in names], 1)
frac = np.stack([(h[cls[k]] > 0.05).mean(0) for k in names], 1)
contrib = np.abs(dA) * h[ok].std(0)
print("classes", names, [int(cls[k].sum()) for k in names])
print("units by |dA| * std of activation (who decides A vs no-A):")
for u in np.argsort(-contrib)[:40]:
    print(f"unit {u:3d} dA {dA[u]:+.2f} dL {dL[u]:+.2f} std {h[ok, u].std():5.2f} mean {means[u]} on {frac[u]}  W8 {W8[:, u]}")
