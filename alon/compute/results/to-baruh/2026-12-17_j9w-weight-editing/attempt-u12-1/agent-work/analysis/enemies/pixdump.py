"""Print raw picture values of one trace row in a window. Usage: pixdump.py EP STEP R0 R1 C0 C1"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

e, s, r0, r1, c0, c1 = map(int, sys.argv[1:7])
res, tr = load_call(0)
i = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0]
p = tr["picture"][i]
print("row", i, "x", tr["x_before"][i])
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{v:3d}" for v in p[r, c0:c1]))
