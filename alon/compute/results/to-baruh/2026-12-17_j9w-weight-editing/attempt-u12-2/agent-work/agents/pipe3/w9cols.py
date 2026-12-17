"""Print W9 columns (per action) and b7 of chosen units: python w9cols.py U1,U2,..."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
w = dict(np.load(ROOT / "base.npz"))
W9, b9, b7, W7 = w["9.weight"], w["9.bias"], w["7.bias"], w["7.weight"]
S = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
print("b9:", " ".join(f"{S[a]}={b9[a]:.3f}" for a in range(12)))
print("unit   b7   |W7|1  | " + " ".join(f"{s:>6s}" for s in S))
for u in [int(v) for v in sys.argv[1].split(",")]:
    c = W9[:, u]
    print(f"{u:4d} {b7[u]:6.3f} {np.abs(W7[u]).sum():6.2f} | " + " ".join(f"{v:6.3f}" for v in c))
