"""Coverage of rising states by the chosen units, split by Mario's speed and by how awake the network is."""
import sys

import numpy as np

from lib import load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
h = t["hidden"]
non = (h > 0.05).sum(1)
units = [277, 289, 254, 503, 469, 402, 318, 113, 141]
S = h[:, units].sum(1)
n = len(h)
dx = np.zeros(n)
dx[1:] = t["x_before"][1:] - t["x_before"][:-1]
dx[t["step"] == 0] = 0
rise = valid & L["ok"] & (rk >= 0)
print("all rising states:", rise.sum())
for lo, hi in ((-99, 0), (0, 1), (1, 4), (4, 8), (8, 99)):
    m = rise & (dx >= lo) & (dx < hi)
    if m.sum():
        print(f"  x change [{lo},{hi}): n={m.sum():4d} covered(S>3) {np.mean(S[m] > 3):.2f}  S median {np.median(S[m]):.1f}  #on median {np.median(non[m]):.0f}  silent(<=4) {np.mean(non[m] <= 4):.2f}")
for lo, hi in ((0, 5), (5, 20), (20, 40), (40, 200)):
    m = rise & (non >= lo) & (non < hi)
    if m.sum():
        print(f"  #on [{lo},{hi}): n={m.sum():4d} covered {np.mean(S[m] > 3):.2f} S median {np.median(S[m]):.1f}")
