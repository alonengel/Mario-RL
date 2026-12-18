"""Where would a new design decide differently from what the logged network played? (recorded maps of one call;
random decisions excluded). usage: diffplay.py NPZ CALL"""
import sys
from collections import Counter
import numpy as np, torch
sys.path.insert(0, "work"); sys.path.insert(0, ".")
from mario_tool import forward
from netlib import stacks_from_trace
path, call = sys.argv[1], sys.argv[2]
w = dict(np.load(path)); units = np.load(path.replace(".npz", "_units.npy"), allow_pickle=True)
old_units = np.load(f"work/units_{call}.npy", allow_pickle=True)
idx, stacks, t = stacks_from_trace(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic, hid = (t[k] for k in ("episode", "step", "x_before", "action", "random", "picture", "hidden"))
with torch.no_grad():
    q, h = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(stacks))
a = (q[:, 1] > q[:, 0]).numpy().astype(int); h = h.numpy()
old_a = (t["q"][idx, 1] > t["q"][idx, 0]).astype(int)       # what the logged network wanted (also on random steps)
d = np.flatnonzero(a != old_a)
print("decisions", len(idx), "different", len(d), "new presses", int((a[d] == 1).sum()), "new releases", int((a[d] == 0).sum()))
kinds = Counter()
for k in d:
    i = idx[k]
    new = "+".join(sorted({units[u][0] for u in np.flatnonzero(h[k][:len(units)] > 0)})) or "-"
    old = "+".join(sorted({old_units[u][0] for u in np.flatnonzero(hid[i][:len(old_units)] > 0)})) or "-"
    kinds[(old, new)] += 1
for (old, new), c in kinds.most_common():
    print(f"  logged [{old}] -> new [{new}]: {c}")
if len(sys.argv) > 3:
    want = sys.argv[3]
    shown = 0
    for k in d:
        i = idx[k]
        new = "+".join(sorted({units[u][0] for u in np.flatnonzero(h[k][:len(units)] > 0)})) or "-"
        old = "+".join(sorted({old_units[u][0] for u in np.flatnonzero(hid[i][:len(old_units)] > 0)})) or "-"
        if f"{old}>{new}" == want and shown < 25:
            p = pic[i]; ys, xs = np.nonzero(p == 3)
            m = (int(ys.max()), int(xs[ys.argmax()])) if len(ys) else None
            en = sorted((int(b) - m[1], int(aa)) for aa, b in zip(*np.nonzero(p == 2))) if m else []
            prev = [tuple(int(v[0]) for v in np.nonzero(pic[i - j] == 3)) for j in (1, 2, 3)]
            print(f"    ep {ep[i]} st {step[i]} x {x[i]} mario {m} prev(row,col) {prev} en {[e for e in en if -2 <= e[0] <= 9]}")
            shown += 1
