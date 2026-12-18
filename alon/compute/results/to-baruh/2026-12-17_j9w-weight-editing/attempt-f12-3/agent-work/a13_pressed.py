"""Standing-still states by location: balance between R+A and R+B, and unit activity."""
import sys
import numpy as np
from lib import load_call, load_w, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=250)
call = int(sys.argv[1])
wpath = sys.argv[2] if len(sys.argv) > 2 else None
tr, res = load_call(call)
h = tr["hidden"].astype(np.float64)
x = tr["x_before"].astype(int)
q = tr["q"].astype(np.float64)
a = tr["action"]
ep = tr["episode"]
n = len(x)
still = np.zeros(n, bool)  # x unchanged versus the previous two decisions and the next one
for e, sl in episodes(tr):
    xs = x[sl]
    s = np.zeros(len(xs), bool)
    s[2:-1] = (xs[2:-1] == xs[1:-2]) & (xs[2:-1] == xs[:-3]) & (xs[2:-1] == xs[3:])
    still[sl] = s
units = [349, 322, 463, 335, 137, 367, 432, 379, 244, 129]
qs = [0.05, 0.25, 0.5, 0.75, 0.95]
print("location: n | quantiles (5,25,50,75,95) of g = Q[R+B]-Q[R+A] | of Q[R+A]-max(non-right) | of Q[R]-Q[R+A] | of Q[R+A+B]-Q[R+A]")
locs = sorted(set(x[still].tolist()))
big = [v for v in locs if (still & (x == v)).sum() >= 15]
for v in big:
    m = still & (x == v)
    g = q[m, 3] - q[m, 2]
    nr = q[m][:, [0, 5, 6, 7, 8, 9, 10, 11]].max(1)
    print(f"x={v:4d} n={m.sum():5d} | g", np.quantile(g, qs), "| R+A-nonright", np.quantile(q[m, 2] - nr, qs), "| R-R+A", np.quantile(q[m, 1] - q[m, 2], qs),
          "| RAB-RA", np.quantile(q[m, 4] - q[m, 2], qs))
    print("        chosen:", {ACT[i]: int((a[m] == i).sum()) for i in range(12) if (a[m] == i).sum()}, " episodes:", sorted(set(ep[m].tolist())))
    print("        mean h", dict(zip(units, np.round(h[m][:, units].mean(0), 1))))
