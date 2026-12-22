"""Step 8 = step 7 with the pit-edge unit capped (at most +10) and the 'high' release unit strengthened (-2 -> -4)."""
import numpy as np
from common import *
from edits import *
from desc import describe_all
w0 = base()
free = free_units(w0)
U_HIGH, U_EDGE, U_CAP = free[1], free[4], free[5]
w = {k: v.copy() for k, v in np.load("log/steps/07/network.npz").items()}
# cap: unit 7 gives 25*ReLU(v-0.2); a second unit takes 25*ReLU(v-0.6) away again  ->  25*min(v-0.2, 0.4) <= 10
new_unit(w, U_CAP, {(62, 6, 4): 1.0}, 0.6, {2: -25.0, 4: -25.0})
for a in A_ACTIONS:
    w["8.weight"][a, U_HIGH] = np.float32(-4.0)
save(w, "work/step8.npz")
print("units: high", U_HIGH, "edge", U_EDGE, "cap", U_CAP)
s7 = dict(np.load("log/steps/07/network.npz"))
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
t, r = load_trace(10); d = describe_all(t)
s, valid = stacks(t)
keep = np.flatnonzero(valid & (d["mr"] >= 0))
q7, _ = run(s7, s[keep]); q, h = run(w, s[keep])
g7, g = q7.argmax(1), q.argmax(1)
dk = {k: v[keep] for k, v in d.items()}; x = t["x_before"][keep]; ep = t["episode"][keep]; stp = t["step"][keep]
early = stp < 450
print("decisions changed vs step 7:", np.mean(g[early] != g7[early]))
m = dk["ground"] & (dk["mr"] == 10) & (dk["pit_dx"] == 1)
print("pit in next column on the ground: A greedy step7", np.isin(g7[m], J).mean(), "-> step8", np.isin(g[m], J).mean(), "n", int(m.sum()))
m = dk["ground"] & (dk["mr"] == 10) & (dk["pit_dx"] == 2)
print("pit two columns ahead on the ground: A greedy step7", np.isin(g7[m], J).mean(), "-> step8", np.isin(g[m], J).mean())
for e_, xs_ in ((7, (2404, 2411, 2418, 2425, 2433)),):
    for x_ in xs_:
        i = np.flatnonzero((ep == e_) & (x == x_))
        if len(i):
            i = i[0]
            print(f"  ep {e_} x {x_}: step7 {ACT[g7[i]]} -> step8 {ACT[g[i]]}  (A-wish {q7[i][J].max() - q7[i][NJ].max():+.1f} -> {q[i][J].max() - q[i][NJ].max():+.1f})")
ch = early & (g != g7)
print("changed decisions: on ground", int((ch & dk["ground"]).sum()), "in air", int((ch & ~dk["ground"]).sum()), "| Mario row hist", np.bincount(dk["mr"][ch], minlength=13))
print("  A -> no A:", int((ch & np.isin(g7, J) & ~np.isin(g, J)).sum()), "| no A -> A:", int((ch & ~np.isin(g7, J) & np.isin(g, J)).sum()))
