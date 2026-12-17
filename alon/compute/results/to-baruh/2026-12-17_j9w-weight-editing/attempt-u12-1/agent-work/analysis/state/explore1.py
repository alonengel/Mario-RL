"""Exploration: first rows per episode, pixel values around Mario at the start."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from util import load_call, NAMES

res, tr = load_call(0)
ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
print({k: (v.shape, v.dtype) for k, v in tr.items()})
for e in range(30):
    m = np.flatnonzero(ep == e)
    s = st[m]
    gaps = np.flatnonzero(np.diff(s) != 1)
    print(f"ep {e:2d} rows {len(m):4d} first step {s[0]:3d} start_steps {res['episodes'][e]['start_steps']:2d} "
          f"x0 {xb[m[0]]:4d} xmax {xb[m].max():4d} gaps {len(gaps)}")

pic = tr["picture"]
v, c = np.unique(pic[:2000], return_counts=True)
top = np.argsort(-c)[:25]
print("most common values:", [(int(v[k]), int(c[k])) for k in top])

# first frame of episode 0, around expected Mario column x/3.05
i = np.flatnonzero(ep == 0)[0]
p = pic[i]
cx = int(round(xb[i] * 84 / 256))
print("ep0 first row x", xb[i], "expected col", cx)
c0, c1 = max(cx - 6, 0), min(cx + 12, 84)
print("     " + " ".join(f"{c:3d}" for c in range(c0, c1)))
for r in range(58, 80):
    print(f"{r:3d}: " + " ".join(f"{int(p[r, c]):3d}" for c in range(c0, c1)))
