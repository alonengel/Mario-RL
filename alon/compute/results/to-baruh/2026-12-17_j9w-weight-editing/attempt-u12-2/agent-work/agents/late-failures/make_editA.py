"""EDIT A: reduce the R+A+B-specific penalty carried by 'stuck-near-pipe' hidden units.
For each unit h in UNITS: pen_h = mean_{a != R+A+B} W9[a,h] - W9[R+A+B,h]  (> 0);  W9[R+A+B,h] += F * pen_h.
python make_editA.py F UNITS(comma) OUT.npz [BASE.npz]"""
import sys

import numpy as np

from common import ROOT

F = float(sys.argv[1])
units = [int(u) for u in sys.argv[2].split(",")]
out = sys.argv[3]
src = sys.argv[4] if len(sys.argv) > 4 else ROOT / "base.npz"
w = dict(np.load(src))
W9 = w["9.weight"].copy()
others = [a for a in range(12) if a != 4]
for h in units:
    pen = W9[others, h].mean() - W9[4, h]
    new = W9[4, h] + F * pen
    print(f"unit {h}: W9[4,{h}] (R+A+B) {W9[4, h]:.4f} -> {new:.4f}  (penalty {pen:.4f}, change {F * pen:+.4f})")
    W9[4, h] = np.float32(new)
w["9.weight"] = W9.astype(np.float32)
np.savez(out, **w)
print("saved", out)
