"""goomba1: print raw pixel values of a picture crop. python pix.py EP STEP R0 R1 C0 C1"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, pic = t["episode"], t["step"], t["picture"]
e, s, r0, r1, c0, c1 = [int(v) for v in sys.argv[1:7]]
i = np.flatnonzero((ep == e) & (step == s))[0]
p = pic[i].astype(int)
print("hist of values (top 20):")
v, c = np.unique(p, return_counts=True)
o = np.argsort(-c)[:20]
print([(int(v[k]), int(c[k])) for k in o])
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{p[r, c]:3d}" for c in range(c0, c1)))
