"""Evaluate the core candidate edits offline (argmax changes by state)."""
import numpy as np
import evalx as E
from syn_common import NAMES, HAS_A

E.baseline_table()
W9 = E.W9b
m = W9.mean(0)

# E2 (first-goomba analyst): R+A+B row, unit 122
dw = np.zeros_like(W9); dw[4, 122] = -0.18
E.report("E2  W9[4,122] -= 0.18", E.new_q(dw))

# T1 threshold table: rows where u153 > 0 and R+A+B is not the argmax: c needed = (Qmax - Q[RAB]) / h153
h153 = E.H[:, 153]
need = (E.Q0.max(1) - E.Q0[:, 4]) / np.maximum(h153, 1e-9)
act = h153 > 0.5
print("\nT1 thresholds c* = (Qmax-Q[RAB])/h153 for rows with h153>0.5 and RAB not argmax")
for lab, s in (("HIGH", E.high), ("MID", E.mid), ("LOW", E.low)):
    for phn, p in (("G", 0), ("U", 1), ("D", 2)):
        ss = s & act & (E.ph == p) & (E.A0 != 4)
        if ss.sum():
            v = need[ss]
            print(f"  {lab} {phn}: n={ss.sum():4d}  c*<0.10: {np.sum(v < 0.10):3d}  <0.15: {np.sum(v < 0.15):3d}  <0.20: {np.sum(v < 0.20):3d}  "
                  f"(of which A held before: {np.sum((v < 0.15) & E.prevA[ss])})")
# the four cut rows
for e, xx in ((1, 675), (13, 678), (23, 678), (5, 834)):
    s = np.flatnonzero((E.ep == e) & (np.abs(E.x - xx) <= 12) & (h153 > 10))
    for i in s[:3]:
        print(f"  ep {e} x {E.x[i]} ph {E.ph[i]} h153 {h153[i]:.1f} argmax {NAMES[E.A0[i]]} Qmax-QRAB {E.Q0[i].max()-E.Q0[i,4]:.2f} c* {need[i]:.3f}")
for c in (0.12,):
    dw = np.zeros_like(W9); dw[4, 153] = c
    E.report(f"T1  W9[4,153] += {c}", E.new_q(dw), show_high=40)

# E1c (low-regime analyst)
dw = np.zeros_like(W9)
for u in (349, 367):
    dw[4, u] = W9[:, u].mean() - W9[4, u]
print("\nE1c deltas:", dw[4, 349], dw[4, 367])
E.report("E1c W9[4,{349,367}] = column mean", E.new_q(dw), show_high=45)

# E1a (low-regime analyst)
dw = np.zeros_like(W9); db = np.zeros(12)
db[4] += 3; dw[4] -= (3 / 90) * m
E.report("E1a b9[4]+=3; W9[4]-=(3/90)m", E.new_q(dw, db), show_high=0)
