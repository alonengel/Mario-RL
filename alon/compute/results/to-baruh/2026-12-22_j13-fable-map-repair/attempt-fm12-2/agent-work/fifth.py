"""The 5th rising decision (Mario has just reached row 5 coming from the floor) at two places:
over pipe 2 (x 600-625) where holding A is needed, and over the second staircase (x 2380-2400) where it hurts.
Which units are on at each? Uses calls 0, 2, 3."""
import sys

import numpy as np

from conv import head
from phases import setup

np.set_printoptions(linewidth=250, precision=1, suppress=True)
units = [277, 289, 254, 503, 469, 402, 318, 113, 141, 46, 118]
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
base = dict(np.load("base.npz"))
for place, lo, hi in (("pipe 2", 598, 628), ("staircase 2", 2378, 2402), ("pipe 3 (from floor)", 715, 735), ("pipe 4", 885, 905), ("staircase 1", 2165, 2195)):
    print(f"=== {place}: states with Mario rising into row 5, x in [{lo},{hi}]")
    rows = []
    for call in (0, 2, 3):
        f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
        q0, _ = head(base, f)
        x, h = t["x_before"], t["hidden"]
        sel = np.flatnonzero(valid & (x >= lo) & (x <= hi) & (L["row"] == 5) & (L["drow"] < 0))
        for j in sel:
            rows.append((call, t["episode"][j], x[j], rk[j], q0[j][A].max() - q0[j][N].max(), h[j, units]))
    if not rows:
        print("   none")
        continue
    print("   call ep     x  rise#  base A-margin | " + " ".join(f"u{u:<4d}" for u in units))
    for r in rows[:14]:
        print(f"   {r[0]:3d} {r[1]:3d} {r[2]:5d}  {r[3]:3d}    {r[4]:+7.2f}     | " + " ".join(f"{v:5.1f}" for v in r[5]))
    arr = np.array([r[5] for r in rows])
    print(f"   n={len(rows)}  mean activation: " + " ".join(f"u{u}:{m:.1f}" for u, m in zip(units, arr.mean(0))))
    print(f"   on-rate (>0.5):       " + " ".join(f"u{u}:{m:.2f}" for u, m in zip(units, (arr > 0.5).mean(0))))
    # other units that separate: computed below
