"""How many hidden units are active, as a function of x and of progress."""
import sys
import numpy as np
from lib import load_call, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = int(sys.argv[1])
tr, res = load_call(call)
h = tr["hidden"].astype(np.float32)
x = tr["x_before"].astype(int)
q = tr["q"].astype(np.float64)
a = tr["action"]
nact = (h > 0).sum(1)
dx = np.zeros(len(x), int)
for e, sl in episodes(tr):
    xs = x[sl]
    dx[sl] = np.append(np.diff(xs), 0)
print("x bin: n, mean #active, frac with <=16 active, mean Q max, mean dx")
for lo in range(0, 1900, 100):
    m = (x >= lo) & (x < lo + 100)
    if m.sum():
        print(f"{lo:5d}-{lo+99:5d}: n={m.sum():5d} act={nact[m].mean():5.1f} sparse={np.mean(nact[m] <= 16):.2f} Qmax={q[m].max(1).mean():7.2f} dx={dx[m].mean():5.2f}")
print("\nhistogram of #active:", np.bincount(nact)[:60])
# sparse regime vs speed
sp = nact <= 16
print("sparse: n", sp.sum(), "mean dx", dx[sp].mean(), "|dx|<=1 frac", np.mean(np.abs(dx[sp]) <= 1))
print("dense : n", (~sp).sum(), "mean dx", dx[~sp].mean(), "|dx|<=1 frac", np.mean(np.abs(dx[~sp]) <= 1))
print("actions in sparse:", {ACT[i]: int((a[sp] == i).sum()) for i in range(12)})
print("actions in dense :", {ACT[i]: int((a[~sp] == i).sum()) for i in range(12)})
# example: first episode listing
e, sl = episodes(tr)[1]
print("\nepisode", e, "x, #active:")
print(" ".join(f"{xx}:{k}" for xx, k in zip(x[sl], nact[sl])))
e, sl = episodes(tr)[2]
print("\nepisode", e, "x, #active:")
print(" ".join(f"{xx}:{k}" for xx, k in zip(x[sl], nact[sl])))
