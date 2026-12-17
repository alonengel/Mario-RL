"""Where on the 7x7 conv grid do the collapse units get their input? For the 15 clean collapse events (collapse2.py),
per grid cell (summed over the 64 channels) the change of the pre-activation feat @ W7[u] between pre and post.
Grid cell (r, c) has receptive field picture rows 8r..8r+35 and columns 8c..8c+35 (conv 8/4 -> 4/2 -> 3/1);
e.g. (6,3) = rows 48-83, cols 24-59, which contains Mario at the base and the lower half of the pipe next to him.
python work/analysis/pipe-zone/spatial.py"""
import numpy as np

from pz import HERE, ROOT, load_trace, load_weights

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W7, b7 = w["7.weight"], w["7.bias"]
z = np.load(ROOT / "work" / "cache" / "feat_000.npz")
frows, feat = z["rows"], z["feat"]
pos_of = {int(r): k for k, r in enumerate(frows)}
Q, X = t["q"], t["x_before"]
ev = []
for e in range(30):
    rows = np.flatnonzero(t["episode"] == e)
    qm = Q[rows].max(1)
    for p in range(3, len(rows)):
        i = rows[p]
        if qm[p] < 5 <= qm[p - 1] and qm[p - 3] >= 20 and any(abs(X[i] - b) <= 6 for b in (722, 898)):
            ev.append((rows[p - 3], i))
pre = np.array([pos_of[a] for a, b in ev])
post = np.array([pos_of[b] for a, b in ev])
Fpre = feat[pre].astype(np.float32).reshape(len(ev), 64, 7, 7)
Fpost = feat[post].astype(np.float32).reshape(len(ev), 64, 7, 7)
print(f"{len(ev)} events. Mean conv-feature energy per cell pre/post (sum over channels):")
print("pre:\n", Fpre.sum(1).mean(0).round(1))
print("post:\n", Fpost.sum(1).mean(0).round(1))
for u in (349, 367, 432, 322, 463, 137, 102, 280, 170, 305, 471, 267):
    Wu = W7[u].reshape(64, 7, 7)
    cpre = (Fpre * Wu).sum(1).mean(0)
    cpost = (Fpost * Wu).sum(1).mean(0)
    d = cpost - cpre
    tot_pre = cpre.sum() + b7[u]
    tot_post = cpost.sum() + b7[u]
    k = np.unravel_index(np.argsort(-np.abs(d).ravel())[:4], d.shape)
    cells = ", ".join(f"({r},{c}):{d[r, c]:+.1f}" for r, c in zip(*k))
    print(f"unit {u:3d}: pre-activation {tot_pre:+6.1f} -> {tot_post:+6.1f}; largest cell changes {cells}")
    if u in (349, 102):
        print("   change map (rows 0-6 top->bottom, cols 0-6 left->right):\n", d.round(1))
