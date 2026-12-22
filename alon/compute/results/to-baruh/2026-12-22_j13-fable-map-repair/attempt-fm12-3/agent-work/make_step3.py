"""Step 3 = step 2 + a new 'rising, 3-6 rows up' unit (hold A through the upper half of a jump),
a re-wired 'low' release unit (works in screen columns 7, 8 and 9) and a weaker 'high' release unit."""
import numpy as np
from common import *
from edits import *
w0 = base()
free = free_units(w0)
U_LOW, U_HIGH, U_RISE = free[0], free[1], free[2]
LOW3 = {(11, 5, 3): 1.0, (11, 5, 4): 1.0, (42, 5, 4): 0.5}
RISE_HIGH = {(11, 3, 3): 1.0, (11, 3, 4): 1.0, (11, 2, 4): 1.0, (54, 3, 3): 1.0, (37, 2, 3): 1.0, (54, 2, 3): 1.0, (38, 2, 4): 1.0, (11, 1, 4): 1.0}
w = base()
add_rise_hold(w)
new_unit(w, U_LOW, LOW3, 0.7, {a: -8.0 for a in A_ACTIONS})
new_unit(w, U_HIGH, HIGH, 0.5, {a: -2.0 for a in A_ACTIONS})
new_unit(w, U_RISE, RISE_HIGH, 1.0, {2: 5.0, 4: 5.0})
add_action_bias(w, left=2.0, idle=1.5)
save(w, "work/step3.npz")
print("units: low", U_LOW, "high", U_HIGH, "rise-high", U_RISE)
z = np.load("work/pool5.npz"); rows, mc, gr, S = z["rows"], z["mc"], z["gr"], z["S"]
s2 = dict(np.load("log/steps/02/network.npz"))
q2, h2 = run(s2, S); q, h = run(w, S)
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
J = [2, 4, 5, 7, 9]
g2 = q2.argmax(1); g = q.argmax(1)
print(f"{'class':24s} {'n':>5s} | P(A) step2 -> step3")
for c in (7, 8, 9):
    cc = ok & (mc == c)
    cls = {"stand ground": cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & (r0 == 10), "rising rows 8-9": cc & (r2 > r3) & (r3 >= 8), "rising row 7": cc & (r2 > r3) & (r3 == 7),
           "rising row 6": cc & (r2 > r3) & (r3 == 6), "rising row 5": cc & (r2 > r3) & (r3 == 5), "rising rows <=4": cc & (r2 > r3) & (r3 <= 4),
           "apex (same row, air)": cc & ~gr & (r2 == r3), "fall rows 5-7": cc & (r2 < r3) & (r3 >= 5) & (r3 <= 7), "fall row 8": cc & (r2 < r3) & (r3 == 8), "fall row 9": cc & (r2 < r3) & (r3 == 9),
           "touch down": cc & (r2 < r3) & (r3 == 10) & gr, "landed 1 ago": cc & gr & (r3 == 10) & (r2 == 10) & (r1 < 10), "landing elevated": cc & gr & (r2 < r3) & (r3 < 10),
           "stand elevated": cc & gr & (r3 < 10) & (r2 == r3) & (r1 == r3)}
    for cn, m in cls.items():
        if m.sum() < 8: continue
        print(f"col {c} {cn:20s} {int(m.sum()):5d} | {np.isin(g2[m], J).mean():.2f} -> {np.isin(g[m], J).mean():.2f}")
