"""LOW2 = ch11@(5,3) + ch11@(5,4) + ch42@(5,4): pre-activation distributions by Mario column and situation (pool of calls 0-3)."""
import numpy as np
from common import *
from desc import describe
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool4.npz"); c3, rows, mc, gr, S = z["c3"].astype(np.float32), z["rows"], z["mc"], z["gr"], z["S"]
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
pre = c3[:, 11, 5, 3] + c3[:, 11, 5, 4] + c3[:, 42, 5, 4]
old = c3[:, 11, 5, 3] + c3[:, 42, 5, 4]
dd = [describe(p) for p in S[:, 3]]
need = np.array([(x["e_dx"] <= 3) or (x["wall_dx"] <= 1) or (x["pit_dx"] <= 1 and x["mr"] == 10) for x in dd])
print("class (col): n | LOW2 P(>1) P(>1.5) P(>2.5) mean | old LOW P(>0.5)")
for c in (7, 8, 9, 10):
    cc = ok & (mc == c)
    cls = {"stand gnd 4f": cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & (r0 == 10), "stand gnd 4f need": cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & (r0 == 10) & need,
           "stand elev 4f": cc & gr & (r3 < 10) & (r2 == r3) & (r1 == r3) & (r0 == r3), "rising r7-9": cc & (r2 > r3) & (r3 >= 7), "rising r<=6": cc & (r2 > r3) & (r3 <= 6),
           "fall row 8": cc & (r2 < r3) & (r3 == 8), "fall row 9": cc & (r2 < r3) & (r3 == 9), "touch down": cc & (r2 < r3) & (r3 == 10) & gr,
           "landed 1 ago": cc & gr & (r3 == 10) & (r2 == 10) & (r1 < 10)}
    for cn, m in cls.items():
        if m.sum() < 8: continue
        x = pre[m]
        print(f" col {c:2d} {cn:18s} n={int(m.sum()):4d} | {np.mean(x > 1):.2f} {np.mean(x > 1.5):.2f} {np.mean(x > 2.5):.2f} mean {x.mean():.2f} | {np.mean(old[m] > 0.5):.2f}")
