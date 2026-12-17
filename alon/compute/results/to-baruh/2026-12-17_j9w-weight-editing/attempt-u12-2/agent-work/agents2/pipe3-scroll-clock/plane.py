"""2D view of two unit pre-activations (current net) over the face groups (unique states, pipes 3 and 4):
prints, per cell of a grid, the dominant groups. Usage: plane.py UX UY [step]"""
import hashlib
import sys
from collections import Counter

import numpy as np

from common import ME, load_call

ux, uy = int(sys.argv[1]), int(sys.argv[2])
step = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
pts = []
seen = set()
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    fc = np.load(ME.parents[1] / "cache" / f"feat{c:03d}.npz")
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    for i in np.flatnonzero(fc["exact"]):
        p = face[i]
        n = None
        if p in (3, 4):
            if k[i] <= 1:
                n = str(k[i])            # 0 = arrival, 1 = next
            elif k[i] >= 3 and scr[i] == 0:
                n = "S" if h[i] < 6 else "r"
        elif pr[i] in (3, 4) and h[i] >= 25:
            n = "P"
        elif pre[i] in (3, 4):
            n = "a"
        if n is None:
            continue
        key = hashlib.md5(d["picture"][fc["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        pts.append((T["zc"][i, ux], T["zc"][i, uy], n))
X = np.array([p[0] for p in pts])
Y = np.array([p[1] for p in pts])
N = [p[2] for p in pts]
xs = np.arange(np.floor(X.min() / step) * step, X.max() + step, step)
ys = np.arange(np.floor(Y.min() / step) * step, Y.max() + step, step)
print(f"x = z{ux} (columns), y = z{uy} (rows); cell = groups present: 0=arrival 1=next a=approach P=pass-rise "
      f"S=static r=rise-at-face (upper case count>=3)")
print("        " + "".join(f"{v:>7.0f}" for v in xs))
for yv in ys[::-1]:
    row = []
    for xv in xs:
        m = [N[i] for i in range(len(N)) if xv <= X[i] < xv + step and yv <= Y[i] < yv + step]
        cnt = Counter(m)
        s = "".join(sorted(cnt.keys(), key=lambda t: "01aPSr".index(t)))
        row.append(f"{s:>7s}")
    print(f"{yv:7.0f} " + "".join(row))
