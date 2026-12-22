"""Step 5 = step 4 + 'a pit is 4-8 tiles ahead and the picture is scrolling -> do not hold A' unit."""
import numpy as np
from common import *
from edits import *
w0 = base()
free = free_units(w0)
U_PIT = free[3]
PIT_AHEAD = {(52, 6, 7): 1.0, (58, 6, 7): 1.0, (23, 6, 7): 1.0, (0, 6, 7): 1.0, (34, 6, 7): 1.0}
w = {k: v.copy() for k, v in np.load("log/steps/04/network.npz").items()}
new_unit(w, U_PIT, PIT_AHEAD, 0.5, {a: -15.0 for a in A_ACTIONS})
save(w, "work/step5.npz")
print("pit unit:", U_PIT)
s4 = dict(np.load("log/steps/04/network.npz"))
z = np.load("work/pool6.npz"); S, X = z["S"], z["x"]
q4, h4 = run(s4, S); q, h = run(w, S)
J = [2, 4, 5, 7, 9]
g4 = q4.argmax(1); g = q.argmax(1)
P = S[:, 3]
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)
first = np.where(pitcol.any(1), pitcol.argmax(1), -1)
gr = np.array([(np.argwhere(p == 3)[0][0] + 1 <= 12 and p[np.argwhere(p == 3)[0][0] + 1, np.argwhere(p == 3)[0][1]] == 1) if (p == 3).sum() == 1 else False for p in P])
print("unit active overall:", (h[:, U_PIT] > 0).mean(), "| greedy action changed in", (g != g4).mean())
for zn, zm in (("pit 1 zone x 900-1140", (X >= 900) & (X <= 1140)), ("pit 2 zone x 1180-1420", (X >= 1180) & (X <= 1420)), ("staircase-2 zone x 2280-2460", (X >= 2280) & (X <= 2460)), ("elsewhere", ~(((X >= 900) & (X <= 1140)) | ((X >= 1180) & (X <= 1420)) | ((X >= 2280) & (X <= 2460))))):
    print(f"\n{zn}: first pit column -> ground: n, P(A) step4 -> step5 | air: n, P(A) step4 -> step5")
    for c in (15, 14, 13, 12, 11, 10, 9, 8, -1):
        m = zm & (first == c)
        if m.sum() < 5: continue
        mg, ma = m & gr, m & ~gr
        print(f"   col {c:2d}: ground {int(mg.sum()):4d} {np.isin(g4[mg], J).mean() if mg.sum() else 0:.2f} -> {np.isin(g[mg], J).mean() if mg.sum() else 0:.2f} | air {int(ma.sum()):4d} {np.isin(g4[ma], J).mean() if ma.sum() else 0:.2f} -> {np.isin(g[ma], J).mean() if ma.sum() else 0:.2f}")
