"""Do hidden units encode Mario's vertical velocity? Contrast rising vs falling airborne rows in NON-stuck contexts
(qmax >= 20), and also 'just landed / about to land' rows.
Usage: python vel_units.py CALL
Effect size d = (mean_rise - mean_fall) / pooled std, for every unit; prints the strongest ones in both
directions with their mean activation on the ground (running) and their A-vs-nonA push."""
import sys
import numpy as np
from common import load, base, HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
W9 = w["9.weight"].astype(np.float64)
H = tr["hidden"].astype(np.float64)
rel = z["mario_reliable"].astype(bool)
og = z["on_ground"].astype(bool)
dy = z["dy"]
normal = z["qmax"] >= 20
rise = rel & ~og & (dy <= -3) & normal
fall = rel & ~og & (dy >= 3) & ~z["landing"].astype(bool) & normal
land = z["landing"].astype(bool) & normal
grun = rel & og & normal & (z["dx"] >= 4)
print(f"rise {rise.sum()} fall {fall.sum()} land {land.sum()} grun {grun.sum()}")
nonA = [0, 1, 3, 6, 8, 10, 11]
pushA = W9[[2, 4, 5]].mean(0) - W9[nonA].mean(0)
mr, mf, ml, mg = H[rise].mean(0), H[fall].mean(0), H[land].mean(0), H[grun].mean(0)
sp = np.sqrt((H[rise].var(0) + H[fall].var(0)) / 2) + 1e-6
d = (mr - mf) / sp
rowl2 = np.sqrt((w["7.weight"].astype(np.float64) ** 2).sum(1))
o = np.argsort(-d)
print("\nunits more active when RISING (d, mean rise, fall, land, ground-run, frac rise>0, frac fall>0, pushA, rowL2)")
for u in o[:15]:
    print(f" {u:4d} d {d[u]:+.2f} | {mr[u]:6.2f} {mf[u]:6.2f} {ml[u]:6.2f} {mg[u]:6.2f} | {np.mean(H[rise][:, u] > 0):.2f} {np.mean(H[fall][:, u] > 0):.2f} | {pushA[u]:+.3f} | {rowl2[u]:.2f}")
print("\nunits more active when FALLING")
for u in o[::-1][:15]:
    print(f" {u:4d} d {d[u]:+.2f} | {mr[u]:6.2f} {mf[u]:6.2f} {ml[u]:6.2f} {mg[u]:6.2f} | {np.mean(H[rise][:, u] > 0):.2f} {np.mean(H[fall][:, u] > 0):.2f} | {pushA[u]:+.3f} | {rowl2[u]:.2f}")
# how separable is rise vs fall from the network's own A-preference?
print("\nmean a_pref: rise", z["a_pref"][rise].mean(), " fall", z["a_pref"][fall].mean(), " land", z["a_pref"][land].mean())
print("frac greedy holds A: rise", z["greedy_holds_A"][rise].mean(), " fall", z["greedy_holds_A"][fall].mean(), " land", z["greedy_holds_A"][land].mean(), " ground-run", z["greedy_holds_A"][grun].mean())
