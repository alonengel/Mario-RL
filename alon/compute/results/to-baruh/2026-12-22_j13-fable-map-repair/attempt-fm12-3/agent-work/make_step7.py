"""Step 7 = step 5 + a 'pit in the next column' unit built from conv feature ch62@(6,4), voting for R+A / R+A+B.
(Replaces the step-6 edit, which gave units 462/263 a vote: unit 462 is also active on flat ground near the start.)"""
import numpy as np
from common import *
from edits import *
from desc import describe_all
w0 = base()
free = free_units(w0)
U_EDGE = free[4]
w = {k: v.copy() for k, v in np.load("log/steps/05/network.npz").items()}
new_unit(w, U_EDGE, {(62, 6, 4): 1.0}, 0.2, {2: 25.0, 4: 25.0})
save(w, "work/step7.npz")
print("edge unit:", U_EDGE)
s5 = dict(np.load("log/steps/05/network.npz")); s6 = dict(np.load("log/steps/06/network.npz"))
J = [2, 4, 5, 7, 9]
t, r = load_trace(7); d = describe_all(t)
s, valid = stacks(t)
keep = valid & (t["step"] < 450) & (d["mr"] >= 0)
q5, _ = run(s5, s[keep]); q6, _ = run(s6, s[keep]); q, h = run(w, s[keep])
dk = {k: v[keep] for k, v in d.items()}; x = t["x_before"][keep]; ep = t["episode"][keep]
g5, g6, g = q5.argmax(1), q6.argmax(1), q.argmax(1)
gr = dk["ground"]
print("decisions changed vs step 5: step 6", np.mean(g6 != g5), "| step 7", np.mean(g != g5))
for dx in (1, 2, 3):
    m = gr & (dk["mr"] == 10) & (dk["pit_dx"] == dx)
    print(f"  ground, pit {dx} ahead: n={int(m.sum())} P(A) step5 {np.isin(g5[m], J).mean():.2f} | step6 {np.isin(g6[m], J).mean():.2f} | step7 {np.isin(g[m], J).mean():.2f}")
for zn, zm in (("x < 400", x < 400), ("x 400-900", (x >= 400) & (x < 900)), ("no pit on screen", dk["pit_dx"] > 20)):
    print(f"  {zn}: changed vs step 5: step6 {int((zm & (g6 != g5)).sum())}, step7 {int((zm & (g != g5)).sum())} of {int(zm.sum())}")
for e_, x_ in ((6, 1359), (23, 1361), (29, 1362)):
    i = np.flatnonzero((ep == e_) & (x == x_))
    if len(i):
        i = i[0]
        print(f"  failed edge decision ep {e_} x {x_}: step5 {ACT[g5[i]]} -> step7 {ACT[g[i]]} (edge unit {h[i, U_EDGE]:.2f})")
ch = np.flatnonzero(g != g5)
print("  step-7 changes: on ground", int(gr[ch].sum()), "in air", int((~gr[ch]).sum()), "| by pit_dx:", np.bincount(np.clip(dk["pit_dx"][ch], -3, 10) + 3, minlength=14))
