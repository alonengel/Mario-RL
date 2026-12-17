"""Print a region of recorded pictures as numbers (gray/10): python dump.py EP STEP [STEP..] --rows r0:r1 --cols c0:c1"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
p = argparse.ArgumentParser()
p.add_argument("ep", type=int)
p.add_argument("steps", type=int, nargs="+")
p.add_argument("--rows", default="40:84")
p.add_argument("--cols", default="0:40")
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, pic, x = t["episode"], t["step"], t["picture"], t["x_before"]
r0, r1 = map(int, a.rows.split(":"))
c0, c1 = map(int, a.cols.split(":"))
for s in a.steps:
    i = np.flatnonzero((ep == a.ep) & (step == s))[0]
    print(f"--- ep {a.ep} step {s} x {x[i]}")
    print("     " + "".join(f"{c % 100:3d}" for c in range(c0, c1)))
    for r in range(r0, r1):
        print(f"{r:3d}: " + "".join(f"{v // 10:3d}" for v in pic[i][r, c0:c1]))
