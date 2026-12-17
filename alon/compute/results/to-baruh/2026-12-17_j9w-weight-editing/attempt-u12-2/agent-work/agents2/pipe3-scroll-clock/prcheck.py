"""List every run-up pass (pipes 2-4) decision by decision with a candidate release value
r = sum(w_u * z_u) - theta, to see where in the rise it would fire. Usage: prcheck.py 'u:w,...' theta"""
import hashlib
import sys

import numpy as np

from common import ME, SHORT, load_call

spec = [(int(a), float(b)) for a, b in (t.split(":") for t in sys.argv[1].split(","))]
theta = float(sys.argv[2])
seen = set()
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    pr = g["passrise"]
    ep, st, x, act = d["episode"], d["step"], d["x_before"], d["action"]
    r = sum(wt * T["zc"][:, u] for u, wt in spec) - theta
    for e in np.unique(ep):
        rows = np.flatnonzero((ep == e) & (pr > 0))
        if len(rows) == 0:
            continue
        # split into separate passes by pipe
        for p in np.unique(pr[rows]):
            rr = rows[pr[rows] == p]
            key = hashlib.md5(d["picture"][rr[0]].tobytes() + d["picture"][rr[-1]].tobytes()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            fire = [i for i in rr if r[i] > 0]
            line = " ".join(f"{x[i]}/h{T['height'][i]:.0f}/{SHORT[act[i]]}/{r[i]:+.0f}" for i in rr)
            print(f"c{c} e{e:2d} pipe {p} {'FIRES' if fire else '     '}: {line}")
