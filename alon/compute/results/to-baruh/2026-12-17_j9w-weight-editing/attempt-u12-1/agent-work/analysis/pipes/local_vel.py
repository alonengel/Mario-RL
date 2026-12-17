"""Local contrast in front of the tall pipes: airborne rising vs falling rows with x in [650,716] or [826,892].
Usage: python local_vel.py CALL"""
import sys
import numpy as np
from common import load, base

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
W9 = w["9.weight"].astype(np.float64)
H = tr["hidden"].astype(np.float64)
xb = tr["x_before"]
og = z["on_ground"].astype(bool)
dy = z["dy"]
zone = ((xb >= 650) & (xb <= 716)) | ((xb >= 826) & (xb <= 892))
found = z["found"].astype(bool)
rise = zone & found & ~og & (dy <= -2)
fall = zone & found & ~og & (dy >= 2)
grd = zone & og
print("rows: rise", rise.sum(), "fall", fall.sum(), "ground", grd.sum())
print("a_pref mean: rise %.2f fall %.2f ground %.2f" % (z["a_pref"][rise].mean(), z["a_pref"][fall].mean(), z["a_pref"][grd].mean()))
print("greedy holds A: rise %.2f fall %.2f ground %.2f" % (z["greedy_holds_A"][rise].mean(), z["greedy_holds_A"][fall].mean(), z["greedy_holds_A"][grd].mean()))
mr, mf, mg = H[rise].mean(0), H[fall].mean(0), H[grd].mean(0)
sp = np.sqrt((H[rise].var(0) + H[fall].var(0)) / 2) + 1e-6
d = (mr - mf) / sp
nonA = [0, 1, 3, 6, 8, 10, 11]
pushRAB = W9[4] - W9[nonA].mean(0)
o = np.argsort(-d)
print("rising > falling:")
for u in o[:12]:
    print(f"  {u:4d} d {d[u]:+.2f} rise {mr[u]:6.2f} fall {mf[u]:6.2f} ground {mg[u]:6.2f} | RAB-nonA w {pushRAB[u]:+.3f}")
print("falling > rising:")
for u in o[::-1][:12]:
    print(f"  {u:4d} d {d[u]:+.2f} rise {mr[u]:6.2f} fall {mf[u]:6.2f} ground {mg[u]:6.2f} | RAB-nonA w {pushRAB[u]:+.3f}")
