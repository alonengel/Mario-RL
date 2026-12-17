import numpy as np, sys
# usage: out b_R b_RA b_RB b_RAB  (per-unit bonus added to W9[action, h] for the 5 blocked units)
out = sys.argv[1]; bR, bRA, bRB, bRAB = [float(v) for v in sys.argv[2:6]]
w = dict(np.load("base.npz"))
for h in [322, 349, 432, 379, 367]:
    for a, b in ((1, bR), (2, bRA), (3, bRB), (4, bRAB)):
        w["9.weight"][a, h] += np.float32(b)
np.savez(out, **w)
