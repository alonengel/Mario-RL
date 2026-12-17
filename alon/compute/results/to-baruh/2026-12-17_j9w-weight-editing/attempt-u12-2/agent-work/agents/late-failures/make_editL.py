"""EDIT L: lower the output bias of the four left actions (L, L+A, L+B, L+A+B) by DELTA.
python make_editL.py DELTA OUT.npz [SRC.npz]"""
import sys

import numpy as np

from common import ROOT

delta = float(sys.argv[1])
out = sys.argv[2]
src = sys.argv[3] if len(sys.argv) > 3 else ROOT / "base.npz"
w = dict(np.load(src))
b9 = w["9.bias"].copy()
for a in (6, 7, 8, 9):
    print(f"b9[{a}] {b9[a]:.4f} -> {b9[a] - delta:.4f}")
    b9[a] = np.float32(b9[a] - delta)
w["9.bias"] = b9.astype(np.float32)
np.savez(out, **w)
print("saved", out)
