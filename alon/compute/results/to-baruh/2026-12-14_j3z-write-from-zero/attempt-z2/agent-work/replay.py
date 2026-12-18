"""Show what a design would decide on the recorded maps of a call (the game itself is not re-played)."""
import sys
import numpy as np
sys.path.insert(0, "work"); sys.path.insert(0, ".")
from netlib import stacks_from_trace
from check1 import net_actions
path, call, e, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
w = dict(np.load(path))
units = np.load(path.replace(".npz", "_units.npy"), allow_pickle=True)
idx, stacks, t = stacks_from_trace(f"log/calls/{call}/trace.npz")
a, q, h = net_actions(w, stacks)
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
for k, i in enumerate(idx):
    if ep[i] != e or not (lo <= step[i] <= hi):
        continue
    p = pic[i]
    ys, xs = np.nonzero(p == 3)
    m = (int(ys.max()), int(xs[ys.argmax()])) if len(ys) else None
    en = [(int(y), int(xx)) for y, xx in zip(*np.nonzero(p == 2))]
    fired = [f"{units[u][0]}@{units[u][1]},{units[u][2]}={h[k][u]:.0f}" for u in np.flatnonzero(h[k] > 0)]
    print(f"st {step[i]:4d} x {x[i]:4d} played {act[i]}{'R' if rnd[i] else ' '} | design {int(a[k])} {fired} | mario {m} en {en}")
