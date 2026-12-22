"""RH4 (hold A while rising through rows 7..5 only) vs RH3: activation by situation, pool of calls 0-4."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool5.npz"); c3, rows, mc, gr, S = z["c3"].astype(np.float32), z["rows"], z["mc"], z["gr"], z["S"]
fz = np.load("work/freeze.npz"); f3, fcol, frow, fmaps = fz["c3"].astype(np.float32), fz["mcol"], fz["mrow"], fz["maps"]
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
def pre_of(c, wts): return sum(wt * c[:, k, R, C] for (k, R, C), wt in wts.items())
RH3 = {(11, 3, 3): 1, (11, 3, 4): 1, (11, 2, 4): 1, (54, 3, 3): 1, (37, 2, 3): 1, (54, 2, 3): 1, (38, 2, 4): 1, (11, 1, 4): 1}
RH4 = {(11, 3, 3): 1, (11, 3, 4): 1, (54, 3, 3): 1, (37, 2, 3): 1, (11, 2, 4): 0.5}
RH5 = {(11, 3, 3): 1, (11, 3, 4): 1, (54, 3, 3): 1, (37, 2, 3): 1}
for name, wts, th in (("RH3 th 1.0", RH3, 1.0), ("RH4 th 1.0", RH4, 1.0), ("RH4 th 0.7", RH4, 0.7), ("RH5 th 0.7", RH5, 0.7)):
    a = np.maximum(pre_of(c3, wts) - th, 0); fa = np.maximum(pre_of(f3, wts) - th, 0)
    print(f"\n{name}: frozen standing maps active {int((fa > 0).sum())}/{len(fa)}")
    for c in (7, 8, 9):
        cc = ok & (mc == c)
        line = []
        for cn, m in (("rise r8-9", cc & (r2 > r3) & (r3 >= 8)), ("r7", cc & (r2 > r3) & (r3 == 7)), ("r6", cc & (r2 > r3) & (r3 == 6)), ("r5", cc & (r2 > r3) & (r3 == 5)), ("r4", cc & (r2 > r3) & (r3 == 4)),
                      ("r<=3", cc & (r2 > r3) & (r3 <= 3)), ("apex r<=5", cc & ~gr & (r2 == r3) & (r3 <= 5)), ("apex r6-9", cc & ~gr & (r2 == r3) & (r3 >= 6)), ("fall r<=8", cc & (r2 < r3) & (r3 <= 8)),
                      ("gnd", cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10)), ("elev", cc & gr & (r3 < 10) & (r2 == r3) & (r1 == r3))):
            x = a[m]
            line.append(f"{cn} {np.mean(x > 0):.2f}/{x.mean():.1f}")
        print(f"   col {c}: " + " | ".join(line))
