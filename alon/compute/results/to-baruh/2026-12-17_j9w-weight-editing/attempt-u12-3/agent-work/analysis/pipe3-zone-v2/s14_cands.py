"""First look at single-entry candidate levers on top of try1 (offline, recorded states of calls 000 and 001).
Sizes are hand-chosen from the needed margins at the critical rows (see s8_contrib.txt); this is not a search."""
import sys

import numpy as np

from evalc import evaluate, rows_detail

CRIT1 = [(1, 61), (13, 58), (23, 70), (17, 69), (1, 62), (13, 59), (23, 71), (2, 103), (17, 75), (17, 76), (22, 87), (25, 63), (14, 63),
         (14, 60), (14, 61), (27, 50), (25, 58), (25, 59), (2, 98)]
CANDS = {
    "null": [],
    "C1 W9[4,153]+0.10": [("9.weight", (4, 153), 0.10)],
    "C2 W9[0,447]-0.10": [("9.weight", (0, 447), -0.10)],
    "C3 W9[4,447]+0.08": [("9.weight", (4, 447), 0.08)],
    "C4 W9[4,189]+0.20": [("9.weight", (4, 189), 0.20)],
    "C5 W9[4,153]+0.05 W9[4,189]+0.10": [("9.weight", (4, 153), 0.05), ("9.weight", (4, 189), 0.10)],
    "C6 W9[2,227]+0.05": [("9.weight", (2, 227), 0.05)],
    "C7 W9[4,322]+0.15": [("9.weight", (4, 322), 0.15)],
    "C8 W9[7,20]-0.10": [("9.weight", (7, 20), -0.10)],
}
pick = sys.argv[1:] or list(CANDS)
for name in pick:
    out, wn = evaluate(name, CANDS[name], show=25)
    rows_detail(1, wn, CRIT1)
