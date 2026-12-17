"""Print a numeric crop of a recorded picture: python peek.py CALL EP STEP [r0 r1 c0 c1]"""
import sys

from common import load_call
import numpy as np

c, e, s = map(int, sys.argv[1:4])
d = load_call(c, feat=False)
i = np.flatnonzero((d["episode"] == e) & (d["step"] == s))[0]
p = d["picture"][i].astype(int)
r0, r1, c0, c1 = (map(int, sys.argv[4:8]) if len(sys.argv) > 4 else (20, 84, 0, 84))
print(f"x={d['x_before'][i]} action={d['action'][i]}")
print("     " + "".join(f"{cc:4d}" for cc in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + "".join(f"{v:4d}" if v != 137 else "   ." for v in p[r, c0:c1]))
