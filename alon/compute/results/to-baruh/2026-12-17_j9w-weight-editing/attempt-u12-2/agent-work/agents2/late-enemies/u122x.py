"""Is unit 122 driven by the goomba or by the scene? At fixed Mario x bins around goomba 1 (x 240-300), compare
h122 for different located gaps (Mario on the ground or in the air)."""
import numpy as np

from common import ROOT, trace

OUT = ROOT / "work" / "agents2" / "late-enemies"
d = np.load(OUT / "gapunits.npz")
G, F, X = d["G"], d["F"], d["X"]
H = []
for call in (0, 1, 2):
    t = trace(call)
    L = np.load(OUT / f"loc_{call}.npz")
    ok = t["exact"] & (L["mc"][:, 0] > 8)
    H.append(t["hidden"][ok].astype(np.float32))
H = np.concatenate(H)
for (x0, x1) in [(230, 245), (245, 260), (260, 275), (275, 290), (290, 305), (760, 780), (780, 800), (800, 820)]:
    m = (X >= x0) & (X < x1)
    s = f"x {x0}-{x1}:"
    for (a, b) in [(-30, 0), (0, 15), (15, 30), (30, 45), (45, 60), (60, 90), (90, 200)]:
        mm = m & (G >= a) & (G < b)
        if mm.sum() >= 2:
            s += f"  gap[{a},{b}) {H[mm, 122].mean():5.1f} n{mm.sum()}"
    mm = m & np.isnan(G)
    if mm.sum():
        s += f"  none {H[mm, 122].mean():5.1f} n{mm.sum()}"
    print(s)
