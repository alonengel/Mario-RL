"""Evaluate static-proof release units (low = near the ground, high = higher up), pooled states of calls 0-2."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool3.npz"); c3, rows, mc, gr = z["c3"], z["rows"], z["mc"], z["gr"]
S = np.load("work/pool3_maps.npy")
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1); c7 = ok & (mc == 7)
static = ok & (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 1] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
mstill = ok & (r0 == r3) & (r1 == r3) & (r2 == r3) & gr
pit = (S[:, :, 11, 4:11] == 0).any(axis=(1, 2))
def f(k, R, C): return c3[:, k, R, C]
units = {
 "LOW a: 11@53+42@54": f(11, 5, 3) + f(42, 5, 4),
 "LOW b: 11@53+42@54+0@63": f(11, 5, 3) + f(42, 5, 4) + f(0, 6, 3),
 "LOW c: b + 47@53": f(11, 5, 3) + f(42, 5, 4) + f(0, 6, 3) + f(47, 5, 3),
 "LOW d: b + 46@54": f(11, 5, 3) + f(42, 5, 4) + f(0, 6, 3) + f(46, 5, 4),
 "HIGH a: 61@(1,3)+61@(2,3)+8@(1,3)+8@(2,3)+20@(1,4)+20@(2,4)+63@(1,4)": f(61, 1, 3) + f(61, 2, 3) + f(8, 1, 3) + f(8, 2, 3) + f(20, 1, 4) + f(20, 2, 4) + f(63, 1, 4),
}
cls = {"static": static, "stand col7 gnd": mstill & c7 & (r3 == 10), "stand col7 elev": mstill & c7 & (r3 < 10), "stand other col": mstill & (mc != 7),
       "rise col7 r7-9": c7 & (r2 > r3) & (r3 >= 7), "rise col7 r<=6": c7 & (r2 > r3) & (r3 <= 6), "rise col7 + pit": c7 & (r2 > r3) & pit, "rise other col": ok & (mc != 7) & (r2 > r3),
       "fall col7 r3-5": c7 & (r2 < r3) & (r3 <= 5), "fall col7 r6": c7 & (r2 < r3) & (r3 == 6), "fall col7 r7": c7 & (r2 < r3) & (r3 == 7), "fall col7 r8": c7 & (r2 < r3) & (r3 == 8),
       "F9": c7 & (r2 < r3) & (r3 == 9), "L1": c7 & (r2 < r3) & (r3 == 10) & gr, "L2": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 < 10), "L3": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 == 10) & (r0 < 10),
       "same row air r8-9": c7 & ~gr & (r2 == r3) & (r3 >= 8), "same row air r<=7": c7 & ~gr & (r2 == r3) & (r3 <= 7),
       "elev landing now": c7 & gr & (r2 < r3) & (r3 < 10), "elev landed 1 ago": c7 & gr & (r2 == r3) & (r1 < r3) & (r3 < 10),
       "fall other col": ok & (mc != 7) & (r2 < r3)}
for name, v in units.items():
    print(f"\n{name}")
    for cn, m in cls.items():
        x = v[m]
        print(f"   {cn:20s} n={len(x):5d} P(>0.5) {np.mean(x > 0.5):.3f} P(>1) {np.mean(x > 1):.3f} P(>2) {np.mean(x > 2):.3f} | mean {x.mean():.2f} p50 {np.percentile(x, 50):.2f} p90 {np.percentile(x, 90):.2f} max {x.max():.2f}")
