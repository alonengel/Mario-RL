"""Step 9 candidate = step 8 + no jump right after landing from pipe 4 (x ~ 950-1000).
A spare hidden unit computes relu(pre305 + pre227 + pre230 - THR): the three units are all high together only
around x 950-1000 (and, less, around x 780-820). It takes K per unit off every action that holds A.
make9.py [THR] [K]"""
import sys
import numpy as np
from bands import spare_units

THR = float(sys.argv[1]) if len(sys.argv) > 1 else 75.0
K = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
base = dict(np.load("base.npz"))
w = {k: v.copy() for k, v in np.load("log/steps/08/network.npz").items()}
used = [u for u in range(512) if not np.array_equal(w["7.weight"][u], base["7.weight"][u])]
u = spare_units(base, 1, skip=used)[0]
print("new unit:", u, " threshold", THR, " weight", -K)
src = (305, 227, 230)
w["7.weight"][u] = sum(base["7.weight"][s].astype(np.float64) for s in src).astype(np.float32)
w["7.bias"][u] = np.float32(sum(float(base["7.bias"][s]) for s in src) - THR)
w["9.weight"][:, u] = 0
for a in (2, 4, 5, 7, 9):
    w["9.weight"][a, u] = np.float32(-K)
w = {k: v.astype(np.float32) for k, v in w.items()}
np.savez("work/try9.npz", **w)
print("saved work/try9.npz")
