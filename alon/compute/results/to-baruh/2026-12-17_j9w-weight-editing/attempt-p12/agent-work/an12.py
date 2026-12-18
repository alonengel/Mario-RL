import numpy as np, sys
sys.path.insert(0, "work")
from feat import head
t = np.load("log/calls/000/trace.npz"); w = dict(np.load("base.npz"))
X = np.load("work/X_000.npy"); valid = np.load("work/valid_000.npy")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]
q, h, pre = head(w, X)
# x speed over the frame stack: x[t] - x[t-3] (movement visible in the stack)
dx3 = np.zeros(len(x)); dx1 = np.zeros(len(x))
for e in np.unique(ep):
    m = np.flatnonzero(ep == e)
    dx3[m[3:]] = x[m[3:]] - x[m[:-3]]; dx1[m[1:]] = x[m[1:]] - x[m[:-1]]
maxq = q.max(1)
HOP = [137, 322, 349, 367, 379, 432, 463, 244, 335, 129]
HEA = [79, 92, 102, 132, 166, 170, 179, 234, 248, 267, 280, 310, 313, 389, 471, 480]
bins = [(-999, -9), (-9, -1), (-1, 1), (1, 6), (6, 12), (12, 20), (20, 30), (30, 999)]
print("stack dx (x[t]-x[t-3]) bin | n | mean maxQ | mean pre of hopeless units ... | mean of healthy units")
for lo, hi in bins:
    m = valid & (dx3 >= lo) & (dx3 < hi)
    if m.sum() == 0: continue
    print(f"[{lo:5d},{hi:5d}) n={m.sum():5d} maxQ {maxq[m].mean():6.1f} | " + " ".join(f"{pre[m][:, u].mean():6.1f}" for u in HOP) + " | " + " ".join(f"{pre[m][:, u].mean():6.1f}" for u in HEA[:6]))
# how cleanly does u349 separate "moving right" (dx3>=20) from "not moving" (|dx3|<=1)?
for u in HOP:
    mv = valid & (dx3 >= 20); sl = valid & (np.abs(dx3) <= 1)
    print(f"u{u}: pre when moving: pct 1/50/99 = " + " ".join(f"{v:7.2f}" for v in np.percentile(pre[mv, u], [1, 50, 99])) + "   still: " + " ".join(f"{v:7.2f}" for v in np.percentile(pre[sl, u], [1, 50, 99])))
