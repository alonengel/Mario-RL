"""Step 4 = step 3 with the 'rising high' unit restricted to rows 5-7 (no forced hold above 5 rows)."""
import numpy as np
from common import *
from edits import *
w0 = base()
free = free_units(w0)
U_LOW, U_HIGH, U_RISE = free[0], free[1], free[2]
LOW3 = {(11, 5, 3): 1.0, (11, 5, 4): 1.0, (42, 5, 4): 0.5}
RISE_MID = {(11, 3, 3): 1.0, (11, 3, 4): 1.0, (54, 3, 3): 1.0, (37, 2, 3): 1.0, (11, 2, 4): 0.5}
w = base()
add_rise_hold(w)
new_unit(w, U_LOW, LOW3, 0.7, {a: -8.0 for a in A_ACTIONS})
new_unit(w, U_HIGH, HIGH, 0.5, {a: -2.0 for a in A_ACTIONS})
new_unit(w, U_RISE, RISE_MID, 1.0, {2: 5.0, 4: 5.0})
add_action_bias(w, left=2.0, idle=1.5)
save(w, "work/step4.npz")
s3 = dict(np.load("log/steps/03/network.npz"))
for k in w:
    n = int((w[k] != s3[k]).sum())
    if n: print("differs from step 3:", k, n)
z = np.load("work/pool5.npz"); rows, mc, gr, S = z["rows"], z["mc"], z["gr"], z["S"]
q3, h3 = run(s3, S); q, h = run(w, S)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
J = [2, 4, 5, 7, 9]
g3 = q3.argmax(1); g = q.argmax(1)
print(f"{'class':26s} {'n':>5s} | P(A) step3 -> step4")
for c in (7, 8, 9):
    cc = ok & (mc == c)
    cls = {"rising rows 8-9": cc & (r2 > r3) & (r3 >= 8), "rising row 7": cc & (r2 > r3) & (r3 == 7), "rising row 6": cc & (r2 > r3) & (r3 == 6), "rising row 5": cc & (r2 > r3) & (r3 == 5),
           "rising row 4": cc & (r2 > r3) & (r3 == 4), "rising rows <=3": cc & (r2 > r3) & (r3 <= 3), "apex rows <=5": cc & ~gr & (r2 == r3) & (r3 <= 5), "fall rows 5-7": cc & (r2 < r3) & (r3 >= 5) & (r3 <= 7)}
    for cn, m in cls.items():
        if m.sum() < 8: continue
        print(f"col {c} {cn:20s} {int(m.sum()):5d} | {np.isin(g3[m], J).mean():.2f} -> {np.isin(g[m], J).mean():.2f}")
