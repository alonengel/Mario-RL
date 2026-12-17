"""Real-data activation of candidate edge features vs. pit-2 screen column p (1-col bins), all states with a
measured camera (camsrc=1) in x 1250-1420, split by tracker phase (G ground / A air)."""
from pathlib import Path

import numpy as np

from common import feats

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
x, feet = D["x"], D["feet"]
FE = [144, 145, 146, 2398, 2399, 1222, 1223, 340, 339, 781, 2692, 782, 2693]
for pit, lo, hi, pk in ((2, 1250, 1430, "p2"), (1, 980, 1140, "p1")):
    p = D[pk]
    m0 = (x >= lo) & (x <= hi) & (D["camsrc"] == 1)
    print(f"===== pit {pit}: rows = p bin, columns = features; value = mean (n)")
    print("  p   n  " + " ".join(f"{f:6d}" for f in FE))
    for b in range(30, 52):
        m = m0 & (p >= b) & (p < b + 1)
        if m.sum() == 0:
            continue
        g = m & (feet >= 71) & (feet <= 73)
        print(f" {b:3d} {m.sum():3d} " + " ".join(f"{F[m, f].mean():6.2f}" for f in FE) + f"   (G n={g.sum()})")
