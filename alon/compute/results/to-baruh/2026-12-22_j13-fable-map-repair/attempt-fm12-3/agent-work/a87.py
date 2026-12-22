"""Step-7 trace (call 10): decisions on the ground with a pit in the next column. Which ones still do not jump, and what is active there?"""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(10); d = describe_all(t)
H = t["hidden"]; Q = t["q"]; x = t["x_before"]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
m = d["ground"] & (d["mr"] == 10) & (d["pit_dx"] == 1)
jc = Q[:, J].max(1) - Q[:, NJ].max(1)
print("pit in next column, on ground: n", int(m.sum()), "| A greedy", np.mean(jc[m] > 0), "| by Mario col:", {int(c): (int((m & (d['mc'] == c)).sum()), round(float(np.mean(jc[m & (d['mc'] == c)] > 0)), 2)) for c in np.unique(d["mc"][m])})
for i in np.flatnonzero(m & (jc <= 0)):
    q = Q[i]; o = np.argsort(-q)[:3]
    p = t["picture"][i]
    print(f"  ep {t['episode'][i]} x {x[i]} Mario col {d['mc'][i]} pit cols {list(np.flatnonzero((p[11] == 0) & (p[12] == 0)))} act {ACT[t['action'][i]]}{'*' if t['random'][i] else ''} | " + ", ".join(f"{ACT[k]} {q[k]:.1f}" for k in o)
          + f" | wish {jc[i]:.1f} | edge unit {H[i, 7]:.2f} u482 {H[i, 482]:.1f} u462 {H[i, 462]:.1f} u263 {H[i, 263]:.1f} u107 {H[i, 107]:.1f}")
# the same for 'pit two columns ahead' by Mario col: wish distribution
m2 = d["ground"] & (d["mr"] == 10) & (d["pit_dx"] == 2)
print("pit two columns ahead: A greedy by Mario col:", {int(c): (int((m2 & (d['mc'] == c)).sum()), round(float(np.mean(jc[m2 & (d['mc'] == c)] > 0)), 2)) for c in np.unique(d["mc"][m2])})
