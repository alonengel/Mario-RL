"""Unit activations at x-matched critical rows: ground A-held run-in (ep 7 / call-0 ep 26), ground braking (eps 6, 16, 18, 8),
edge presses, and airborne crossers at the same x. Also Q gaps L-RAB, RB-RAB, L-RB.
python work/analysis/pit1/p7_rows.py"""
import numpy as np

from p5_groups import D, ep_rows
from pitcommon import NAMES, SHORT
from pitcommon2 import H

HC = {0: H(0), 1: H(1)}
UNITS = [37, 370, 382, 322, 349, 432, 397, 447, 230, 20, 429, 153, 148, 446, 132, 102, 463, 137, 244, 335]
SETS = [
    ("run-in A held (c1 e7)", 1, 7, 1039, 1110),
    ("run-in A held (c0 e26)", 0, 26, 1039, 1110),
    ("run-in A held, rescued (c0 e2)", 0, 2, 1037, 1108),
    ("brake (c1 e6)", 1, 6, 1061, 1109),
    ("brake (c1 e16)", 1, 16, 1058, 1111),
    ("brake (c1 e18)", 1, 18, 1061, 1110),
    ("brake + edge press (c1 e8)", 1, 8, 1057, 1110),
    ("edge press after release (c0 e17)", 0, 17, 1070, 1111),
    ("crosser in the air (c1 e3)", 1, 3, 1046, 1114),
    ("crosser in the air (c1 e10)", 1, 10, 1050, 1118),
]
print("units:", " ".join(f"{u:>5d}" for u in UNITS))
for name, call, e, x0, x1 in SETS:
    d = D(call)
    Hc = HC[call]
    print(f"--- {name}")
    print("   x  ph act  pA  Qmax  L-RAB  RB-RAB  L-RB |" + "".join(f" u{u:<4d}" for u in UNITS))
    for i in ep_rows(call, e):
        if not (x0 <= d["x"][i] <= x1):
            continue
        j = Hc["pos"][int(i)]
        q = Hc["q"][j]
        hh = Hc["h"][j]
        print(f"{d['x'][i]:5d} {d['phase'][i]}  {SHORT[NAMES[d['act'][i]]] + ('*' if d['rnd'][i] else ''):4s} {int(d['prevA'][i])} "
              f"{q.max():6.1f} {q[6] - q[4]:6.2f} {q[3] - q[4]:6.2f} {q[6] - q[3]:6.2f} |"
              + "".join(f" {hh[u]:5.1f}" for u in UNITS))
