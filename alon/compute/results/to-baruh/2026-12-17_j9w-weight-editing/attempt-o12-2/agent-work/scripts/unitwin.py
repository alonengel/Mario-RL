"""Unit activations for several episodes within an x window: python unitwin.py CALLDIR EPS(comma) X0 X1 units(comma)"""
import sys

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d = sys.argv[1]
eps = [int(s) for s in sys.argv[2].split(",")]
x0, x1 = int(sys.argv[3]), int(sys.argv[4])
units = [int(s) for s in sys.argv[5].split(",")]
t = np.load(f"{d}/trace.npz")
for e in eps:
    rows = np.flatnonzero(t["episode"] == e)
    print(f"== ep {e}   (step x act Qbest | " + " ".join(f"h{h}" for h in units) + ")")
    for i in rows:
        if x0 <= t["x_before"][i] <= x1:
            hv = t["hidden"][i].astype(np.float32)
            print(f"  {t['step'][i]:4d} {t['x_before'][i]:4d} {S[t['action'][i]]:>3s}{'*' if t['random'][i] else ' '} {t['q'][i].max():6.1f} | "
                  + " ".join(f"{hv[h]:5.1f}" for h in units))
