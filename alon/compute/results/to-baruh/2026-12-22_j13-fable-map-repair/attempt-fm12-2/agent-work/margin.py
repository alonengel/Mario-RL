"""How strongly does the network prefer A-actions, by situation? (baseline trace statistics)"""
import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
L = labels(t)
q = t["q"]
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
RT = [1, 2, 3, 4]
LF = [6, 7, 8, 9]
mA = q[:, A].max(1) - q[:, N].max(1)       # > 0: an A-action is chosen
mL = q[:, LF].max(1) - q[:, RT].max(1)     # > 0: left preferred to right
ok = L["ok"]
# leave out the two stuck episodes for the statistics
stuck = np.isin(t["episode"], [17, 19]) & (t["step"] > 300)
ok = ok & ~stuck
cls = {
    "ground": ok & L["below"] & (L["drow"] == 0),
    "rise": ok & (L["drow"] < 0),
    "fall_air": ok & (L["drow"] > 0) & ~L["below"],
    "fall_land": ok & (L["drow"] > 0) & L["below"],
    "air_same": ok & ~L["below"] & (L["drow"] == 0),
}
pc = [5, 25, 50, 75, 95]
print("A-margin = best A-action Q - best non-A Q; percentiles", pc)
for k, m in cls.items():
    print(f"{k:10s} n={m.sum():5d} A-margin {np.percentile(mA[m], pc)}  frac>0 {np.mean(mA[m] > 0):.2f} | left-margin {np.percentile(mL[m], pc)} frac>0 {np.mean(mL[m] > 0):.2f}")
print("\nby distance to the nearest enemy on the right (same row +-1), ground states:")
g = cls["ground"]
for d in (1, 2, 3, 4, 5, 6, 99):
    m = g & (L["edist"] == d)
    if m.sum():
        print(f"  dist {d:2d} n={m.sum():4d} A-margin {np.percentile(mA[m], pc)} frac>0 {np.mean(mA[m] > 0):.2f} qmax {np.median(q[m].max(1)):.1f}")
print("falling in air, by enemy distance:")
g = cls["fall_air"] | cls["air_same"]
for d in (1, 2, 3, 4, 5, 6, 99):
    m = g & (L["edist"] == d)
    if m.sum():
        print(f"  dist {d:2d} n={m.sum():4d} A-margin {np.percentile(mA[m], pc)} frac>0 {np.mean(mA[m] > 0):.2f} qmax {np.median(q[m].max(1)):.1f}")
print("\nspread of q inside a state (max - min), percentiles:", np.percentile(q[ok].max(1) - q[ok].min(1), pc))
print("gap between best and 2nd best:", np.percentile(np.sort(q[ok], 1)[:, -1] - np.sort(q[ok], 1)[:, -2], pc))
print("action histogram without the stuck parts:", np.bincount(t["action"][ok & ~t["random"]], minlength=12))
