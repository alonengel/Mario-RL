"""Step 2 = step 1 + static-proof release units + preference for right-moving actions. Verifies on recorded states."""
import numpy as np
from common import *
from edits import *
w0 = base()
free = free_units(w0)
w = base(); add_rise_hold(w); add_release_units(w, free[0], free[1]); add_action_bias(w, left=2.0, idle=1.5)
save(w, "work/step2.npz")
z = np.load("work/pool3.npz"); rows, mc, gr = z["rows"], z["mc"], z["gr"]
S = np.load("work/pool3_maps.npy")
q0, h0 = run(w0, S); q, h = run(w, S)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1); c7 = ok & (mc == 7)
static = ok & (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 1] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
J = [2, 4, 5, 7, 9]; RT = [1, 2, 3, 4]
g0 = q0.argmax(1); g = q.argmax(1)
cls = {"static": static, "rise col7 r7-9": c7 & (r2 > r3) & (r3 >= 7), "rise col7 r<=6": c7 & (r2 > r3) & (r3 <= 6), "rise other col": ok & (mc != 7) & (r2 > r3),
       "fall col7 r<=5": c7 & (r2 < r3) & (r3 <= 5), "fall col7 r6-7": c7 & (r2 < r3) & (r3 >= 6) & (r3 <= 7), "fall col7 r8": c7 & (r2 < r3) & (r3 == 8), "F9": c7 & (r2 < r3) & (r3 == 9),
       "L1": c7 & (r2 < r3) & (r3 == 10) & gr, "L2": c7 & (r3 == 10) & gr & (r2 == 10) & (r1 < 10), "stand gnd col7": c7 & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & (r0 == 10),
       "elev landing now": c7 & gr & (r2 < r3) & (r3 < 10), "fall other col": ok & (mc != 7) & (r2 < r3), "all": ok}
print(f"{'class':20s} {'n':>6s} | P(A) base -> new | P(right) base -> new | low unit P(>0) mean | high unit P(>0) mean")
for cn, m in cls.items():
    print(f"{cn:20s} {int(m.sum()):6d} | {np.isin(g0[m], J).mean():.2f} -> {np.isin(g[m], J).mean():.2f} | {np.isin(g0[m], RT).mean():.2f} -> {np.isin(g[m], RT).mean():.2f} | "
          f"{(h[m, free[0]] > 0).mean():.2f} {h[m, free[0]].mean():.2f} | {(h[m, free[1]] > 0).mean():.2f} {h[m, free[1]].mean():.2f}")
print("new greedy hist:", np.bincount(g[ok], minlength=12))
