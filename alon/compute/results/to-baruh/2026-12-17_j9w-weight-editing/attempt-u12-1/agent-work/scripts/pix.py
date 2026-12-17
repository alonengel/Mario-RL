"""Print raw pixel values of one recorded picture. Usage: python pix.py CALL EP STEP R0 R1 C0 C1"""
import sys
import numpy as np
from util import load_call

call, e, s, r0, r1, c0, c1 = map(int, sys.argv[1:8])
res, tr = load_call(call)
i = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0]
p = tr["picture"][i]
print("x_before", tr["x_before"][i], "unique values (count) in whole picture:")
v, c = np.unique(p, return_counts=True)
top = np.argsort(-c)[:12]
print(" ", [(int(v[k]), int(c[k])) for k in top])
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{int(p[r, c]):3d}" for c in range(c0, c1)))
