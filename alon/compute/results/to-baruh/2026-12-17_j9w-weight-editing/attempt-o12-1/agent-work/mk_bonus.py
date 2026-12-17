import numpy as np, sys
b = float(sys.argv[1]); out = sys.argv[2]
acts = [int(a) for a in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 2, 3, 4]
w = dict(np.load("base.npz"))
units = [322, 349, 432, 379, 367]
for h in units:
    for a in acts:
        w["9.weight"][a, h] += np.float32(b)
np.savez(out, **w)
