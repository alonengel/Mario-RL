"""Print raw pixel values of one recorded picture (rows r0..r1, cols c0..c1)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, pic = t["episode"], t["step"], t["picture"]
e, s = int(sys.argv[1]), int(sys.argv[2])
r0, r1, c0, c1 = [int(v) for v in sys.argv[3:7]]
i = np.flatnonzero((ep == e) & (step == s))[0]
p = pic[i]
vals, cnt = np.unique(p, return_counts=True)
top = np.argsort(-cnt)[:12]
print("most common values:", [(int(vals[k]), int(cnt[k])) for k in top])
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(r0, r1):
    print(f"{r:3d}: " + " ".join(f"{int(v):3d}" for v in p[r, c0:c1]))
