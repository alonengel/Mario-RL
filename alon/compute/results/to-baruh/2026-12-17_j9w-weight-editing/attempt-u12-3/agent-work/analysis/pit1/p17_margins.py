"""Winning margins of the new argmax at the key pit rows under P1 / P2 / P1+P2 (exact hidden, call-001 W9 + edit):
new action, runner-up, gap, and whether the runner-up would hold/press A."""
import numpy as np

from evalpit import HC, apply
from p5_groups import at
from pitcommon import HAS_A, NAMES, SHORT

KEYS = [(1, 8, 1081), (1, 8, 1091), (1, 16, 1082), (1, 16, 1093), (1, 18, 1085), (1, 18, 1096), (1, 6, 1085),
        (1, 6, 1096), (1, 7, 1039), (1, 7, 1050), (0, 26, 1039), (0, 26, 1050)]
EDITS = {"P1": {"w9": [(4, 382, 1.00), (7, 432, -0.15)]}, "P2": {"w9": [(3, 432, 0.20)]},
         "P1+P2": {"w9": [(4, 382, 1.00), (7, 432, -0.15), (3, 432, 0.20)]}}
for name, ed in EDITS.items():
    W9, b9 = apply(ed)
    out = []
    for c, e, x in KEYS:
        _, r = at(c, e, x)
        Hc = HC[c]
        q = Hc["h"][Hc["pos"][int(r)]] @ W9.T + b9
        o = np.argsort(-q)
        out.append(f"c{c}e{e}x{x}: {SHORT[NAMES[o[0]]]} > {SHORT[NAMES[o[1]]]}{'(A)' if HAS_A[o[1]] else ''} by {q[o[0]] - q[o[1]]:.2f}")
    print(name)
    for s in out:
        print("   ", s)
