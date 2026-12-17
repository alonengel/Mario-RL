"""Print raw picture values (rows R0..R1, cols C0..C1) of one decision, with the level x of each column.
Usage: python work/analysis/pairs/a03_pix.py CALL EP STEP R0 R1 C0 C1"""
import sys
import numpy as np
from pairlib import load, col_to_x

call, e, s, r0, r1, c0, c1 = map(int, sys.argv[1:8])
res, tr, z = load(call)
i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
cam = int(z["camera_x"][i])
p = tr["picture"][i]
print(f"x_before {tr['x_before'][i]} cam {cam} mario col pred {z['mario_col_pred'][i]:.1f} feet {z['mario_row_bottom'][i]}")
print("     " + " ".join(f"{c:4d}" for c in range(c0, c1)))
print("  lx " + " ".join(f"{col_to_x(cam, c):4.0f}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"r{r:3d} " + " ".join(f"{p[r, c]:4d}" for c in range(c0, c1)))
