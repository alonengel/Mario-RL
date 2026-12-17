"""W9 columns (call-001 weights) and activity by regime (both calls) for candidate units.
python work/analysis/pit1/p9_cols.py"""
import numpy as np

from pitcommon import NAMES, weights
from pitcommon2 import H

w = weights(1)
W9 = w["9.weight"].astype(np.float64)
U = [432, 322, 349, 382, 370, 37, 137, 335, 463, 397, 367, 379, 447, 230, 20, 148, 446]
print("unit | " + " ".join(f"{n:>6s}" for n in NAMES) + " | mean")
for u in U:
    c = W9[:, u]
    print(f"u{u:3d} | " + " ".join(f"{v:+6.3f}" for v in c) + f" | {c.mean():+.3f}")
for call in (0, 1):
    Hc = H(call)
    qm = Hc["q"].max(1)
    regs = {"LOW": qm <= 5, "MID": (qm > 5) & (qm <= 50), "HIGH": qm > 50}
    print(f"\ncall {call}: rows " + ", ".join(f"{k} {v.sum()}" for k, v in regs.items()))
    for u in U:
        s = []
        for k, m in regs.items():
            hv = Hc["h"][m, u]
            s.append(f"{k} on {np.mean(hv > 0) * 100:5.1f}% mean {hv.mean():5.2f} p90 {np.percentile(hv, 90):5.1f} max {hv.max():5.1f}")
        print(f"  u{u:3d}: " + " | ".join(s))
