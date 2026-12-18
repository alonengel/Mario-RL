"""Per-episode list of the decisions where a new design differs from the logged network of a call (recorded maps).
usage: diffeps.py NPZ CALL"""
import sys, json
import numpy as np, torch
sys.path.insert(0, "work"); sys.path.insert(0, ".")
from mario_tool import forward
from netlib import stacks_from_trace
path, call = sys.argv[1], sys.argv[2]
w = dict(np.load(path)); units = np.load(path.replace(".npz", "_units.npy"), allow_pickle=True)
old_units = np.load(f"work/units_{call}.npy", allow_pickle=True)
res = json.load(open(f"log/calls/{call}/result.json"))
end = {r["episode"]: r["end"] for r in res["episodes"]}
idx, stacks, t = stacks_from_trace(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic, hid = (t[k] for k in ("episode", "step", "x_before", "action", "random", "picture", "hidden"))
with torch.no_grad():
    q, h = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(stacks))
a = (q[:, 1] > q[:, 0]).numpy().astype(int); h = h.numpy()
old_a = (t["q"][idx, 1] > t["q"][idx, 0]).astype(int)
for e in range(30):
    d = [k for k in np.flatnonzero((a != old_a) & (ep[idx] == e))]
    if not d:
        continue
    first = d[0]; i = idx[first]
    lab = lambda k: "+".join(sorted({units[u][0] for u in np.flatnonzero(h[k][:len(units)] > 0)})) or "-"
    olab = lambda i: "+".join(sorted({old_units[u][0] for u in np.flatnonzero(hid[i][:len(old_units)] > 0)})) or "-"
    p = pic[i]; ys, xs = np.nonzero(p == 3)
    m = (int(ys.max()), int(xs[ys.argmax()])) if len(ys) else None
    en = sorted((int(b) - m[1], int(aa)) for aa, b in zip(*np.nonzero(p == 2))) if m else []
    print(f"ep {e:2d} ({end[e]:5s}) {len(d):3d} diffs; first at st {step[i]} x {x[i]} {'RANDOM step ' if rnd[i] else ''}logged [{olab(i)}] -> new [{lab(first)}] mario {m} en {[v for v in en if -2 <= v[0] <= 8]}")
