"""Print pixel values of a picture region: python pixels.py EP STEP r0 r1 c0 c1"""
import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x = t["episode"], t["step"], t["x_before"]
e, s, r0, r1, c0, c1 = [int(v) for v in sys.argv[1:7]]
i = np.flatnonzero((ep == e) & (step == s))[0]
p = t["picture"][i]
print("x_before", x[i])
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{int(v):3d}" for v in p[r, c0:c1]))
