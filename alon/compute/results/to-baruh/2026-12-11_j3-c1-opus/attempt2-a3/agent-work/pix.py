import sys
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
t = dict(np.load(ROOT / "log/calls/000/trace.npz"))
row = int(sys.argv[1]); r0, r1, c0, c1 = (int(a) for a in sys.argv[2:6])
p = t["picture"][row].astype(int)
vals, cnt = np.unique(p, return_counts=True)
print("most common values:", sorted(zip(cnt, vals))[-6:])
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{v:3d}" for v in p[r, c0:c1]))
