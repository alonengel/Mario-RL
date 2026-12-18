import numpy as np, sys
sys.path.insert(0, "work")
from feat import head
t = np.load("log/calls/000/trace.npz"); w = dict(np.load("base.npz"))
X = np.load("work/X_000.npy"); valid = np.load("work/valid_000.npy")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]
q, h, pre = head(w, X)
dx3 = np.zeros(len(x)); maxx = np.zeros(len(x))
for e in np.unique(ep):
    m = np.flatnonzero(ep == e); dx3[m[3:]] = x[m[3:]] - x[m[:-3]]; maxx[m] = np.maximum.accumulate(x[m])
still = valid & (np.abs(dx3) <= 2)
cats = {
 "start(x<60)": still & (x < 60) & (maxx < 120),
 "wall434": still & (np.abs(x - 434) <= 1),
 "wall594": still & (np.abs(x - 594) <= 1),
 "wall722": still & (np.abs(x - 722) <= 1),
 "wall898": still & (np.abs(x - 897) <= 2),
 "leftedge": still & (maxx - x >= 100),
 "moving": valid & (dx3 >= 30),
}
live = np.flatnonzero((h > 0).mean(0) > 0)
print("category counts:", {k: int(v.sum()) for k, v in cats.items()})
print("unit " + " ".join(f"{k:>12s}" for k in cats))
for u in live:
    row = [h[m][:, u].mean() if m.sum() else np.nan for m in cats.values()]
    if max(row[:-1]) < 0.5: continue
    print(f"u{u:3d} " + " ".join(f"{v:12.2f}" for v in row))
print("action counts per category:")
for k, m in cats.items():
    print(f"  {k:12s}", np.bincount(a[m], minlength=12))
print("mean Q - max per category:")
np.set_printoptions(precision=2, suppress=True, linewidth=200)
for k, m in cats.items():
    if m.sum(): print(f"  {k:12s} maxQ {q[m].max(1).mean():7.2f}", (q[m] - q[m].max(1, keepdims=True)).mean(0))
