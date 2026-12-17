"""Offline effects of the proposed hand edits (on top of step 1 = work/try1.npz) on the recorded states of calls 000
and 001. For each proposal: regime counts, A-consequences by phase, all changed rows with Qmax > 50, plus every changed
MID row in the pipe zone (x 560-920), and the effect at the critical rows of the 11 call-001 deaths.
python work/analysis/pipe3-zone-v2/s20_final.py [NAME ...]"""
import sys

import numpy as np

from evalc import _load, apply, evaluate, qs, rows_detail
from p3c import SHORT, weights

PROPS = {
    "P1 W9[4,322]+0.17": [("9.weight", (4, 322), 0.17)],
    "P2 W9[4,367]-0.40 W9[4,463]+0.25": [("9.weight", (4, 367), -0.40), ("9.weight", (4, 463), 0.25)],
    "P1+P2": [("9.weight", (4, 322), 0.17), ("9.weight", (4, 367), -0.40), ("9.weight", (4, 463), 0.25)],
}
CRIT = [(1, 61), (13, 58), (23, 70), (0, 58), (19, 59), (19, 60), (17, 69), (17, 51), (17, 52), (20, 57), (20, 58), (2, 74), (22, 63),
        (0, 64), (0, 65), (1, 65), (1, 66), (13, 62), (13, 63), (13, 64), (19, 66), (19, 67), (23, 74), (23, 75), (23, 76),
        (2, 103), (17, 75), (22, 87), (25, 63), (14, 60), (14, 61)]
names = sys.argv[1:] or list(PROPS)
for name in names:
    out, wn = evaluate(name, PROPS[name], show=60)
    w1 = weights(1)
    for call in (0, 1):
        d = _load(call)
        q0, q1 = qs(call, w1), qs(call, wn)
        a0, a1 = q0.argmax(1), q1.argmax(1)
        qmax = q0.max(1)
        sel = np.flatnonzero((a0 != a1) & (qmax > 5) & (qmax <= 50) & (d["x"] >= 560) & (d["x"] <= 920))
        print(f"   call {call:03d} MID changes in the pipe zone: {len(sel)}: " + "; ".join(
            f"e{d['ep'][j]}p{d['pos'][j]}x{d['x'][j]}{'GUDA?'[d['ph'][j]]}{int(d['prevA'][j])}:{SHORT[a0[j]]}>{SHORT[a1[j]]}" for j in sel[:60]))
    print("   critical rows (call 001):")
    rows_detail(1, wn, CRIT)
