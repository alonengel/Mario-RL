"""Candidate 'coming down near the ground' units (Mario col 7): activation by class, pooled traces."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool.npz"); c3, rows, mc, gr, pit, en = z["c3"], z["rows"], z["mc"], z["gr"], z["pit"], z["en"]
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1); c7 = ok & (mc == 7)
cls = {
 "F9": c7 & (r3 == 9) & (r2 < 9), "F8": c7 & (r3 == 8) & (r2 < 8), "F7": c7 & (r3 == 7) & (r2 < 7), "F<=6": c7 & (r3 <= 6) & (r2 < r3),
 "L1": c7 & (r3 == 10) & gr & (r2 < 10), "L2": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 < 10), "L3": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 == 10) & (r0 < 10),
 "S": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 == 10) & (r0 == 10), "S enemy near": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 == 10) & (r0 == 10) & en,
 "R9": c7 & (r3 == 9) & (r2 == 10), "R8": c7 & (r3 == 8) & (r2 > 8), "R7": c7 & (r3 == 7) & (r2 > 7), "R<=6": c7 & (r3 <= 6) & (r2 > r3),
 "R any + pit": c7 & (r2 > r3) & pit, "same row 8-9": c7 & (r3 >= 8) & (r3 <= 9) & (r2 == r3), "apex<=7": c7 & (r3 <= 7) & (r2 == r3),
 "elevated stand": c7 & gr & (r3 < 10) & (r2 == r3) & (r1 == r3),
 "col!=7 falling": ok & (mc != 7) & (r2 < r3), "col!=7 rising": ok & (mc != 7) & (r2 > r3), "col!=7 ground still": ok & (mc != 7) & gr & (r2 == r3) & (r1 == r3),
}
def f(ch, R, C): return c3[:, ch, R, C]
units = {
 "FA = 11@53+42@54+47@53+12@43": f(11, 5, 3) + f(42, 5, 4) + f(47, 5, 3) + f(12, 4, 3),
 "FB = 8@33+20@34+61@33": f(8, 3, 3) + f(20, 3, 4) + f(61, 3, 3),
 "FC = 63@34": f(63, 3, 4),
 "LA = 44@64": f(44, 6, 4),
 "ALL = FA+FB+FC+LA": f(11, 5, 3) + f(42, 5, 4) + f(47, 5, 3) + f(12, 4, 3) + f(8, 3, 3) + f(20, 3, 4) + f(61, 3, 3) + f(63, 3, 4) + f(44, 6, 4),
}
for name, v in units.items():
    print(f"\n{name}")
    for cn, m in cls.items():
        x = v[m]
        print(f"   {cn:20s} n={len(x):4d} frac>0.5 {np.mean(x > 0.5):.2f} >1 {np.mean(x > 1):.2f} >2 {np.mean(x > 2):.2f} >3 {np.mean(x > 3):.2f} | mean {x.mean():.2f} p10 {np.percentile(x, 10):.2f} p50 {np.percentile(x, 50):.2f} p90 {np.percentile(x, 90):.2f}")
