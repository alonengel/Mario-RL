"""Build candidate networks (float32, only 9.weight changed) into this folder and report their offline effect.
No scoring call is made here. Uses work/scripts/edit_tools.py (check_and_save, effect on cached features)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from edit_tools import base, check_and_save, effect  # noqa: E402


def e2(w):
    w["9.weight"][4, 122] -= np.float32(0.18)          # R+A+B row, Goomba-close unit


def e1c(w, frac):
    W = w["9.weight"]
    for u in (349, 367):                                # R+A+B row, pipe-lip units
        W[4, u] += np.float32(frac * (W[:, u].mean() - W[4, u]))


cands = {
    "cand_E2.npz": lambda w: e2(w),
    "cand_E2_E1chalf.npz": lambda w: (e2(w), e1c(w, 0.5)),
    "cand_E2_E1c.npz": lambda w: (e2(w), e1c(w, 1.0)),
}
for name, f in cands.items():
    w = base()
    f(w)
    check_and_save(w, HERE / name)
    out, *_ = effect(w, 0, quiet=True)
    print(name, out)
    print("   W9[4,122] %.4f  W9[4,349] %.4f  W9[4,367] %.4f" % (w["9.weight"][4, 122], w["9.weight"][4, 349], w["9.weight"][4, 367]))
