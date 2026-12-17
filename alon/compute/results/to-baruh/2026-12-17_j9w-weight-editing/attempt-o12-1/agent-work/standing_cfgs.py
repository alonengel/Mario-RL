"""For a few hand-picked bonus settings, print the action mix in standing-at-pipe states (analysis only)."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call = "000"
t, r = load_trace(call)
w0 = dict(np.load("base.npz"))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F)
ep, x = t["episode"], t["x_before"]
same = np.r_[False, (ep[1:] == ep[:-1]) & (x[1:] == x[:-1])]
U = [322, 349, 432, 379, 367]
cfgs = [(0.03, 0.03, 0.03, 0.03), (0.03, 0.03, 0.04, 0.03), (0.03, 0.03, 0.045, 0.03), (0.04, 0.03, 0.04, 0.03)]
for cfg in cfgs:
    w = {k: v.copy() for k, v in w0.items()}
    for h in U:
        for a, b in zip((1, 2, 3, 4), cfg):
            w["9.weight"][a, h] += np.float32(b)
    Q, _ = head(w, F)
    print("=== R,RA,RB,RAB bonus per unit:", cfg)
    for name, xs in [("pipe2", (585, 600)), ("pipe3", (718, 723)), ("pipe4", (893, 899)), ("edge612", (610, 614)), ("edge812", (810, 814))]:
        m = ok & same & (x >= xs[0]) & (x <= xs[1]) & (Q0.max(1) < 6)
        print(f"  {name:8s} n={m.sum():5d}:", " ".join(f"{n}={k}" for n, k in zip(NAMES, np.bincount(Q[m].argmax(1), minlength=12)) if k))
    hi = ok & (Q0.max(1) >= 15)
    print("  hiQ changed:", (Q[hi].argmax(1) != Q0[hi].argmax(1)).sum(), "of", hi.sum())
