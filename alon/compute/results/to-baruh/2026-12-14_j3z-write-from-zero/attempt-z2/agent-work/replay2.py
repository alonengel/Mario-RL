"""What a design would decide on the recorded maps of a call, next to what was played (the game is not re-played).
usage: replay2.py NPZ CALL x0 x1 ep [ep ...]"""
import sys
import numpy as np, torch
sys.path.insert(0, "work"); sys.path.insert(0, ".")
from mario_tool import forward
from netlib import stacks_from_trace
path, call, x0, x1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
eps = [int(a) for a in sys.argv[5:]]
w = dict(np.load(path)); units = np.load(path.replace(".npz", "_units.npy"), allow_pickle=True)
idx, stacks, t = stacks_from_trace(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic = (t[k] for k in ("episode", "step", "x_before", "action", "random", "picture"))
sel = np.flatnonzero(np.isin(ep[idx], eps) & (x[idx] >= x0) & (x[idx] <= x1))
with torch.no_grad():
    q, h = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(stacks[sel]))
a = (q[:, 1] > q[:, 0]).numpy(); h = h.numpy()
last = None
for k, j in enumerate(sel):
    i = idx[j]
    if ep[i] != last:
        print("=== episode", ep[i]); last = ep[i]
    p = pic[i]
    ys, xs = np.nonzero(p == 3)
    m = (int(ys.max()), int(xs[ys.argmax()])) if len(ys) else None
    en = sorted((int(b) - m[1], int(aa)) for aa, b in zip(*np.nonzero(p == 2))) if m else []
    fired = " ".join(f"{units[u][0]}" for u in np.flatnonzero(h[k][:len(units)] > 0))
    pits = [c - m[1] for c in range(16) if p[12, c] == 0 and p[11, c] == 0] if m else []
    print(f"st {step[i]:4d} x {x[i]:4d} played {act[i]}{'R' if rnd[i] else ' '} design {int(a[k])} {fired:18s} mario {m} en(dc,row) {[e for e in en if -2 <= e[0] <= 8]} pit dc {pits}")
