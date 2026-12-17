"""Unit 122 (and a few others) by region x gap x Mario on ground / in the air (located), calls 0-2."""
import numpy as np

from common import ROOT, trace

OUT = ROOT / "work" / "agents2" / "late-enemies"
d = np.load(OUT / "gapunits.npz")
G, F, X, C = d["G"], d["F"], d["X"], d["C"]
H = []
for call in (0, 1, 2):
    t = trace(call)
    L = np.load(OUT / f"loc_{call}.npz")
    ok = t["exact"] & (L["mc"][:, 0] > 8)
    H.append(t["hidden"][ok].astype(np.float32))
H = np.concatenate(H)
regions = [("goomba1 x<400", (X < 400)), ("gap p2-p3 600-735", (X >= 600) & (X < 735)),
           ("pair p3-p4 735-905", (X >= 735) & (X < 905)), ("x 905-1400", (X >= 905) & (X < 1400)),
           ("pair2 1400-1600", (X >= 1400) & (X < 1600)), ("x>=1600", X >= 1600)]
bins = [(-30, -5), (-5, 10), (10, 25), (25, 40), (40, 60), (60, 90), (90, 400)]
for u in (122, 139, 129, 15):
    print(f"\n=== unit {u}: mean activation / % active, ground = located feet <= 8 px, air = feet > 8")
    for name, m in regions:
        for ph, pm in (("ground", F <= 8), ("air", F > 8)):
            s = f"{name:20s} {ph:6s}"
            for (a, b) in bins:
                mm = m & pm & (G >= a) & (G < b)
                if mm.sum() >= 3:
                    s += f" [{a},{b}) {H[mm, u].mean():4.1f}/{100 * (H[mm, u] > 0).mean():3.0f}%/n{mm.sum():<4d}"
                else:
                    s += f" [{a},{b})    -        "
            mm = m & pm & np.isnan(G)
            if mm.sum():
                s += f" none {H[mm, u].mean():4.1f}/{100 * (H[mm, u] > 0).mean():3.0f}%/n{mm.sum()}"
            print(s)
