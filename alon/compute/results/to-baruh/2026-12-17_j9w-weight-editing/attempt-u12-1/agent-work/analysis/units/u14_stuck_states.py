"""Stuck sub-states (call 0, offline): pipe-2 top at the left edge (x 600-620, Mario at screen x <= 8) vs the ground
between pipes 2 and 3 (x 625-700) vs the pipe-3 base (x 701-736) vs the pipe-4 base (x 860-912).
Greedy action mix, median gaps of the rightward actions, and the mean activation of the active units in each sub-state.
Usage: python work/analysis/units/u14_stuck_states.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

res, tr = load_call(0)
w = base()
W9 = w["9.weight"]
W9c = W9 - W9.mean(0, keepdims=True)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
G = np.load(HERE / "unit_groups.npz")
units = G["trained"]
H = tr["hidden"].astype(np.float32)
Q = tr["q"].astype(np.float64)
qmax = Q.max(1)
g = np.argmax(Q, 1)
xb = tr["x_before"]
st = qmax < 5
edge = z["at_left_edge"]
S = {
    "pipe-2 top, left edge (x600-620)": st & (xb >= 600) & (xb <= 620) & edge,
    "ground between pipes 2-3 (x625-700)": st & (xb >= 625) & (xb <= 700),
    "pipe-3 base (x701-736)": st & (xb >= 701) & (xb <= 736),
    "pipe-4 base (x860-912)": st & (xb >= 860) & (xb <= 912),
    "playing (q>=5)": ~st,
}
cols = list(S)
M = np.array([H[S[k]][:, units].mean(0) for k in cols]).T     # (units, sets)
for k in cols:
    m = S[k]
    c = np.bincount(g[m], minlength=12) / m.sum()
    top = np.argsort(-c)[:4]
    gp = Q[m].max(1)[:, None] - Q[m]
    print(f"{k}: {m.sum()} rows | greedy " + ", ".join(f"{NAMES[t]} {c[t]:.0%}" for t in top) +
          " | median gap R+A {:.2f} R+B {:.2f} R+A+B {:.2f} R {:.2f}".format(*np.median(gp[:, [2, 3, 4, 1]], 0)) +
          f" | on_ground {z['on_ground'][m].mean():.0%}")
print("\nunit | " + " | ".join(c[:22] for c in cols) + " | W9c R+A  R+B  R+A+B  A  L+A+B  up")
order = np.argsort(-(M[:, 0] - M[:, 2]))
for k in list(order[:12]) + list(order[-10:]):
    u = units[k]
    print(f"{u:4d} | " + " | ".join(f"{v:22.2f}" for v in M[k]) +
          f" | {W9c[2, u]:+.2f} {W9c[3, u]:+.2f} {W9c[4, u]:+.2f} {W9c[5, u]:+.2f} {W9c[9, u]:+.2f} {W9c[11, u]:+.2f}")
