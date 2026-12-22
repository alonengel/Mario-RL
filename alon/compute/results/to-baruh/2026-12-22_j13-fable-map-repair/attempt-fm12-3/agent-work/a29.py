"""Candidate 'just landed at ground level (col 7)' units from conv3 features at the bottom row of cells."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); ok = L["ok"]
t, _ = load_trace(0); d = describe_all(t)
dk = {k: v[keepidx] for k, v in d.items()}
mc = dk["mc"]; gr = dk["ground"]
r0, r1, r2, r3 = rows.T
at10 = ok & (r3 == 10) & gr
S = at10 & (r2 == 10) & (r1 == 10) & (r0 == 10)
cls = {
 "L1 col7": at10 & (r2 < 10) & (mc == 7), "L2 col7": at10 & (r2 == 10) & (r1 < 10) & (mc == 7), "L3 col7": at10 & (r2 == 10) & (r1 == 10) & (r0 < 10) & (mc == 7),
 "S col7": S & (mc == 7), "S col7 enemy<=3": S & (mc == 7) & (dk["e_dx"] <= 3), "S col7 wall<=2": S & (mc == 7) & (dk["wall_dx"] <= 2),
 "L1 other col": at10 & (r2 < 10) & (mc != 7), "L2 other col": at10 & (r2 == 10) & (r1 < 10) & (mc != 7), "S other col": S & (mc != 7),
 "row9 rising": ok & (r3 == 9) & (r2 == 10), "row9 falling": ok & (r3 == 9) & (r2 < 9), "air rows<=8 rising": ok & (r3 <= 8) & (r2 > r3), "air rows<=8 other": ok & (r3 <= 8) & (r2 <= r3),
 "elevated ground (row<10, on solid, still)": ok & gr & (r3 < 10) & (r2 == r3) & (r1 == r3),
}
def feat(ch, R, C):
    return c3[:, ch, R, C]
units = {
 "U1 = 58@(6,3)+23@(6,4)+44@(6,4)": feat(58, 6, 3) + feat(23, 6, 4) + feat(44, 6, 4),
 "U2 = 0@(6,3)+24@(6,4)": feat(0, 6, 3) + feat(24, 6, 4),
 "U3 = 33@(6,4)": feat(33, 6, 4),
 "U4 = 3@(6,3)": feat(3, 6, 3),
 "U12 = U1+U2": feat(58, 6, 3) + feat(23, 6, 4) + feat(44, 6, 4) + feat(0, 6, 3) + feat(24, 6, 4),
 "U124 = U1+U2+3@(6,3)": feat(58, 6, 3) + feat(23, 6, 4) + feat(44, 6, 4) + feat(0, 6, 3) + feat(24, 6, 4) + feat(3, 6, 3),
}
for name, v in units.items():
    print(f"\n{name}")
    for cn, m in cls.items():
        x = v[m]
        if len(x) == 0: continue
        print(f"   {cn:42s} n={len(x):4d} frac>0.3 {np.mean(x > 0.3):.2f} >0.5 {np.mean(x > 0.5):.2f} >1 {np.mean(x > 1):.2f} >2 {np.mean(x > 2):.2f} | mean {x.mean():.2f} p50 {np.percentile(x, 50):.2f} p90 {np.percentile(x, 90):.2f} max {x.max():.2f}")
