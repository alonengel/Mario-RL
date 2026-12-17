import numpy as np, sys
# usage: out bR bRA bRB bRAB  -> per-unit bonus on the 5 blocked units
out = sys.argv[1]; vals = [float(v) for v in sys.argv[2:6]]
w = dict(np.load("base.npz"))
for h in [322, 349, 432, 379, 367]:
    for a, b in zip((1, 2, 3, 4), vals):
        w["9.weight"][a, h] += np.float32(b)
np.savez(out, **w)
