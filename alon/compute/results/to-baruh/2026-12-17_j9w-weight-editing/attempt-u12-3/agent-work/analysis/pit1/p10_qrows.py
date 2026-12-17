"""Full Q vectors (relative to the max, call-001 weights) for the critical pit rows of both calls."""
import numpy as np

from p5_groups import D, groups
from pitcommon import NAMES, SHORT
from pitcommon2 import H

HC = {0: H(0), 1: H(1)}
G = groups()
print("group              c ep    x ph pA act  | " + " ".join(f"{SHORT[n]:>5s}" for n in NAMES))
for name in ("BRAKE_G", "TRAP_G", "EDGE_PRESS", "TAKEOFF", "HOLD2", "APEX_AIR", "AIRPRESS", "EARLY_PRESS", "CUT"):
    for c, r in G[name]:
        d = D(c)
        q = HC[c]["q"][HC[c]["pos"][int(r)]]
        q = q - q.max()
        print(f"{name:18s} {c} {d['ep'][r]:2d} {d['x'][r]:4d} {d['phase'][r]}  {int(d['prevA'][r])}  "
              f"{SHORT[NAMES[d['act'][r]]] + ('*' if d['rnd'][r] else ''):4s} | " + " ".join(f"{v:5.2f}" for v in q))
