"""Exploratory candidate (late area): remove unit 227's R+A-specific push (not recommended, see report).

At k1 of the jump after the pit-1 landing, unit 227 is 5.0-6.1 in the 4 games that held A (and died on the mid blocks)
and 0-2.7 in the games that released (and passed under the blocks); its column gives R+A +0.54 over R+B.
Edit: 9.weight[2,227] = mean(9.weight[1,227], 9.weight[3,227])  (R+A gets the average of R and R+B, as in the
enemies-area replay of round 1). Built on work/try1.npz. Writes work/analysis/late/cand_u227ra.npz.
Usage: python work/analysis/late/make_cand_u227.py"""
import numpy as np
from latelib import ROOT, HERE

w = {k: v.copy() for k, v in np.load(ROOT / "work" / "try1.npz").items()}
old = float(w["9.weight"][2, 227])
w["9.weight"][2, 227] = np.float32((w["9.weight"][1, 227] + w["9.weight"][3, 227]) / 2)
print(f"9.weight[2,227]: {old:.4f} -> {float(w['9.weight'][2, 227]):.4f}")
for k, v in w.items():
    assert v.dtype == np.float32, k
np.savez(HERE / "cand_u227ra.npz", **w)
