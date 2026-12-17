"""Activation of chosen units along an episode window: python unitseq.py CALLDIR EP K0 K1 h1,h2,..."""
import sys

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, e, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
units = [int(s) for s in sys.argv[5].split(",")]
t = np.load(f"{d}/trace.npz")
rows = np.flatnonzero(t["episode"] == e)
print("  k     x  act  Qbest | " + " ".join(f"h{h:<4d}" for h in units))
for k in range(k0, min(k1, len(rows))):
    i = rows[k]
    hv = t["hidden"][i].astype(np.float32)
    print(f"{k:3d} {t['x_before'][i]:5d} {S[t['action'][i]]:>4s}{'*' if t['random'][i] else ' '} {t['q'][i].max():6.1f} | "
          + " ".join(f"{hv[h]:5.1f}" for h in units))
