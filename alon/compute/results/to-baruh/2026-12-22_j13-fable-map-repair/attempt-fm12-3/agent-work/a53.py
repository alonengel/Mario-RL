"""How do the two step-2 release units behave when Mario is NOT in column 7?  (step-2 trace, call 3: units 0 and 1 are recorded)"""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(3); d = describe_all(t)
s, valid = stacks(t)
u0, u1 = t["hidden"][:, 0], t["hidden"][:, 1]
def mrow(p):
    ms = np.argwhere(p == 3); return ms[:, 0].max() if len(ms) else -1
rows = np.array([[mrow(s[i, f]) for f in range(4)] for i in range(len(s))])
r0, r1, r2, r3 = rows.T
ok = valid & (rows >= 0).all(1) & (t["step"] < 450)
mc, gr = d["mc"], d["ground"]
static = ok & (s[:, 0] == s[:, 3]).all(axis=(1, 2)) & (s[:, 1] == s[:, 3]).all(axis=(1, 2)) & (s[:, 2] == s[:, 3]).all(axis=(1, 2))
need = (d["e_dx"] <= 3) | (d["wall_dx"] <= 1) | ((d["pit_dx"] <= 1) & (d["mr"] == 10))
print("col | class: n, u0 P(>0) mean-when-active, u1 P(>0) mean-when-active")
for c in (7, 8, 9, 10):
    cc = ok & (mc == c)
    cls = {"stand ground 4f": cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & (r0 == 10), "stand ground 4f + need jump": cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & (r0 == 10) & need,
           "stand elevated 4f": cc & gr & (r3 < 10) & (r2 == r3) & (r1 == r3) & (r0 == r3), "static": cc & static,
           "rising": cc & (r2 > r3), "falling rows<=8": cc & (r2 < r3) & (r3 <= 8), "falling row 9": cc & (r2 < r3) & (r3 == 9), "touch down row 10": cc & (r2 < r3) & (r3 == 10) & gr,
           "landing elevated": cc & (r2 < r3) & (r3 < 10) & gr}
    for cn, m in cls.items():
        if m.sum() < 5: continue
        a0 = u0[m]; a1 = u1[m]
        print(f" {c:2d} | {cn:28s} n={int(m.sum()):4d} | u0 {np.mean(a0 > 0):.2f} {a0[a0 > 0].mean() if (a0 > 0).any() else 0:.2f} | u1 {np.mean(a1 > 0):.2f} {a1[a1 > 0].mean() if (a1 > 0).any() else 0:.2f}")
