"""Candidate 'rising, 3-6 rows up' units: activation by situation (pool of calls 0-4) and on frozen standing maps."""
import numpy as np
from common import *
from desc import describe
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool5.npz"); c3, rows, mc, gr, S = z["c3"].astype(np.float32), z["rows"], z["mc"], z["gr"], z["S"]
fz = np.load("work/freeze.npz"); f3, fcol, frow, fmaps = fz["c3"].astype(np.float32), fz["mcol"], fz["mrow"], fz["maps"]
fwall = np.array([(fcol[i] + 1 <= 15 and fmaps[i][frow[i], fcol[i] + 1] == 1) for i in range(len(fmaps))])
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
dd = [describe(p) for p in S[:, 3]]
need = np.array([(x["e_dx"] <= 3) or (x["wall_dx"] <= 1) or (x["pit_dx"] <= 1 and x["mr"] == 10) for x in dd])
pitnear = np.array([(x["pit_dx"] <= 6) for x in dd])
def pre_of(c, wts): return sum(wt * c[:, k, R, C] for (k, R, C), wt in wts.items())
RH1 = {(11, 3, 3): 1, (11, 3, 4): 1, (11, 2, 3): 1, (11, 2, 4): 1, (54, 3, 3): 1}
RH2 = dict(RH1); RH2.update({(37, 2, 3): 1, (54, 2, 3): 1, (38, 2, 4): 1, (11, 1, 4): 1})
RH3 = {(11, 3, 3): 1, (11, 3, 4): 1, (11, 2, 4): 1, (54, 3, 3): 1, (37, 2, 3): 1, (54, 2, 3): 1, (38, 2, 4): 1, (11, 1, 4): 1}
designs = {"RH1 th .5": (RH1, .5), "RH2 th .5": (RH2, .5), "RH3 (no 11@(2,3)) th .5": (RH3, .5), "RH3 th 1.0": (RH3, 1.0)}
classes = []
for c in (7, 8, 9, 10):
    cc = ok & (mc == c)
    classes += [(f"c{c} rise r8-9", cc & (r2 > r3) & (r3 >= 8)), (f"c{c} rise r7", cc & (r2 > r3) & (r3 == 7)), (f"c{c} rise r6", cc & (r2 > r3) & (r3 == 6)), (f"c{c} rise r5", cc & (r2 > r3) & (r3 == 5)),
                (f"c{c} rise r<=4", cc & (r2 > r3) & (r3 <= 4)), (f"c{c} fall r<=8", cc & (r2 < r3) & (r3 <= 8)), (f"c{c} fall r9-10", cc & (r2 < r3) & (r3 >= 9)),
                (f"c{c} gnd clear", cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & ~need), (f"c{c} gnd need", cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & need),
                (f"c{c} elev stand", cc & gr & (r3 < 10) & (r2 == r3) & (r1 == r3)), (f"c{c} apex", cc & ~gr & (r2 == r3))]
for name, (wts, th) in designs.items():
    a = np.maximum(pre_of(c3, wts) - th, 0); fa = np.maximum(pre_of(f3, wts) - th, 0)
    print(f"\n{name}: frozen standing maps active {int((fa > 0).sum())} of {len(fa)} (wall ahead {int(((fa > 0) & fwall).sum())}, ground-level {int(((fa > 0) & (frow == 10)).sum())}); max {fa.max():.2f}")
    for cn, m in classes:
        if m.sum() < 10: continue
        x = a[m]
        print(f"   {cn:16s} n={int(m.sum()):5d} P(>0) {np.mean(x > 0):.2f} P(>1) {np.mean(x > 1):.2f} mean {x.mean():.2f} p10 {np.percentile(x, 10):.2f} p50 {np.percentile(x, 50):.2f}")
