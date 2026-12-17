"""Check the contents of the detector-variant file against base.npz."""
import numpy as np
from common import ROOT, OUT

b = dict(np.load(ROOT / "base.npz"))
n = dict(np.load(OUT / "detector_theta20_c0.1.npz"))
for k in b:
    dd = int((b[k] != n[k]).sum())
    if dd:
        print(k, "changed", dd, "dtype", n[k].dtype)
U = [322, 349, 367, 379]
print("b7 of", U, b["7.bias"][U], "sum", b["7.bias"][U].sum())
print("new b7[177]", n["7.bias"][177], " old", b["7.bias"][177])
print("old W9[:,177]", np.round(b["9.weight"][:, 177], 3))
print("new W9[:,177]", np.round(n["9.weight"][:, 177], 3))
print("row check", np.abs(n["7.weight"][177] - b["7.weight"][U].sum(0)).max())
