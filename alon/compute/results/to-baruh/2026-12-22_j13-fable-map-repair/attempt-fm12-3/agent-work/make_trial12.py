"""Trial: step 7 + (a) 'high' release unit -2 -> -8, (b) a capped (+10) 'pit within the next columns' trigger from ch0@(6,6)
for the stair top when Mario is in screen columns 9-10.  Offline check on the step-7 trace."""
import numpy as np
from common import *
from edits import *
from desc import describe_all
w0 = base()
free = free_units(w0)
U_HIGH, U_T, U_TC = free[1], free[5], free[6]
w = {k: v.copy() for k, v in np.load("log/steps/07/network.npz").items()}
for a in A_ACTIONS:
    w["8.weight"][a, U_HIGH] = np.float32(-8.0)
new_unit(w, U_T, {(0, 6, 6): 1.0}, 0.2, {2: 25.0, 4: 25.0})
new_unit(w, U_TC, {(0, 6, 6): 1.0}, 0.6, {2: -25.0, 4: -25.0})
save(w, "work/trial12.npz")
s7 = dict(np.load("log/steps/07/network.npz"))
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
t, r = load_trace(10); d = describe_all(t)
s, valid = stacks(t)
keep = np.flatnonzero(valid & (d["mr"] >= 0) & (t["step"] < 450))
q7, _ = run(s7, s[keep]); q, h = run(w, s[keep])
g7, g = q7.argmax(1), q.argmax(1)
dk = {k: v[keep] for k, v in d.items()}; x = t["x_before"][keep]
gr = dk["ground"]; mr = dk["mr"]
pic = t["picture"][keep]
pitcol = (pic[:, 11, :] == 0) & (pic[:, 12, :] == 0)
first = np.where(pitcol.any(1), pitcol.argmax(1), 99)
trig = h[:, U_T] - h[:, U_TC]
print("decisions changed vs step 7:", np.mean(g != g7), "| trigger active:", np.mean(trig > 0), "| trigger active with no pit on the map:", np.mean(trig[first == 99] > 0))
top = gr & (mr == 6) & (x >= 2416) & (x <= 2442)
cls = [("stair top, standing (x 2416-2442)", top), ("  col 8", top & (dk["mc"] == 8)), ("  col 9", top & (dk["mc"] == 9)), ("  col 10", top & (dk["mc"] == 10)),
       ("air above/near stair top rows 4-6, x 2400-2440", ~gr & (mr >= 4) & (mr <= 6) & (x >= 2400) & (x <= 2440) & (dk["dr"] >= 0)),
       ("ordinary pit, ground dx 1", gr & (mr == 10) & (dk["pit_dx"] == 1) & (x < 1500)), ("  dx 2", gr & (mr == 10) & (dk["pit_dx"] == 2) & (x < 1500)), ("  dx 3", gr & (mr == 10) & (dk["pit_dx"] == 3) & (x < 1500)),
       ("  dx 4-6", gr & (mr == 10) & (dk["pit_dx"] >= 4) & (dk["pit_dx"] <= 6) & (x < 1500)),
       ("ordinary pit ahead dx<=3, falling rows 8-10", ~gr & (dk["dr"] > 0) & (mr >= 8) & (dk["pit_dx"] <= 3) & (x < 1500)),
       ("ordinary pit ahead dx<=3, falling rows <=7", ~gr & (dk["dr"] > 0) & (mr <= 7) & (dk["pit_dx"] <= 3) & (x < 1500)),
       ("falling rows 5-7 (all)", ~gr & (dk["dr"] > 0) & (mr >= 5) & (mr <= 7)), ("rising rows 5-7 (all)", ~gr & (dk["dr"] < 0) & (mr >= 5) & (mr <= 7)), ("landing elevated", gr & (dk["dr"] > 0) & (mr < 10))]
print(f"{'class':48s} {'n':>5s} | trigger active | P(A) step7 -> trial")
for cn, m in cls:
    if m.sum() < 3: continue
    print(f"{cn:48s} {int(m.sum()):5d} | {np.mean(trig[m] > 0):.2f} | {np.isin(g7[m], J).mean():.2f} -> {np.isin(g[m], J).mean():.2f}")
