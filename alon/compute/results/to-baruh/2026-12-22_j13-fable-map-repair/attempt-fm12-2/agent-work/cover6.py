"""Coverage of the 'about to land' unit group, and where it is on by mistake. Awake states of calls 0, 2-5."""
import sys

import numpy as np

from design6b import DATA

np.set_printoptions(linewidth=220, precision=2, suppress=True)
groups = {"337": [337], "337 218 150": [337, 218, 150], "337 218 150 162": [337, 218, 150, 162], "337 218 150 475": [337, 218, 150, 475], "337 218 150 162 475 492": [337, 218, 150, 162, 475, 492]}
if len(sys.argv) > 1:
    groups = {" ".join(sys.argv[1:]): [int(v) for v in sys.argv[1:]]}
th = 0.5
for name, units in groups.items():
    num = {}
    for f, ok, L, rk, stand, prel, prel2, near, wall, pit, t in DATA:
        h = t["hidden"]
        x = t["x_before"]
        S = h[:, units].sum(1)
        conds = {
            "lands next/in 2, enemy": ok & (prel | prel2) & near & (rk < 0), "lands next/in 2, wall<=3": ok & (prel | prel2) & (rk < 0) & (wall <= 3),
            "lands next/in 2, other": ok & (prel | prel2) & (rk < 0) & ~near & (wall > 3),
            "| stand enemy<=3": ok & stand & (L["edist"] <= 3), "stand wall<=2": ok & stand & (wall <= 2), "stand pit<=2": ok & stand & (pit <= 2) & (L["row"] == 10),
            "stand on stair-2 top": ok & stand & (x >= 2410) & (x <= 2450) & (L["row"] == 6), "stand other": ok & stand & (L["edist"] > 3) & (wall > 2),
            "rising": ok & (rk >= 0), "air higher (not landing soon)": ok & ~L["below"] & (rk < 0) & ~prel & ~prel2,
        }
        for k, m in conds.items():
            a, b, c = num.get(k, (0, 0, 0.0))
            num[k] = (a + (S[m] > th).sum(), b + m.sum(), c + S[m].sum())
    print(f"{name}:")
    print("    " + " | ".join(f"{k} {a / max(b, 1):.2f} (act {c / max(b, 1):.1f})" for k, (a, b, c) in num.items()))
