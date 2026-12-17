"""Spot checks for REPORT.md: u432 in airborne crosser rows (x 1029-1110), in the pipe-4 descent (air, x 930-990),
and at the crossers' ground take-off rows; u37 at the run-in rows x ~1074."""
import numpy as np

from p5_groups import C1_CROSS, D
from pitcommon2 import H

HC = {0: H(0), 1: H(1)}
vals = {"air 1029-1110 crossers": [], "air 930-990 all": [], "ground 990-1026 crossers": []}
for call in (0, 1):
    d = D(call)
    Hc = HC[call]
    for i in d["rows"]:
        if int(i) not in Hc["pos"]:
            continue
        e, x, ph = d["ep"][i], d["x"][i], d["phase"][i]
        h = Hc["h"][Hc["pos"][int(i)], 432]
        if (call, e) in C1_CROSS and ph in "UDA" and 1029 <= x <= 1110:
            vals["air 1029-1110 crossers"].append((h, call, e, x))
        if ph in "UDA" and 930 <= x <= 990:
            vals["air 930-990 all"].append((h, call, e, x))
        if (call, e) in C1_CROSS and ph == "G" and 990 <= x <= 1026:
            vals["ground 990-1026 crossers"].append((h, call, e, x))
for k, v in vals.items():
    a = np.array([t[0] for t in v])
    top = sorted(v, key=lambda t: -t[0])[:4]
    print(f"{k}: n={len(a)} max {a.max():.2f} frac>0.5 {np.mean(a > 0.5):.2f} mean {a.mean():.2f}; top: "
          + ", ".join(f"c{c}e{e}x{x}:{h:.1f}" for h, c, e, x in top))
