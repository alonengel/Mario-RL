"""Which hidden units make action P beat action Q in a set of decisions?
a6_contrib.py CALL P Q [stalled|progress|all]   (P, Q are action numbers; set = decisions where best == P)"""
import sys
import numpy as np
from lib import load_call, load_w, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call, P, Q = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
ctx = sys.argv[4] if len(sys.argv) > 4 else "all"
tr, res = load_call(call)
w = load_w()
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
x, q, h = tr["x_before"].astype(int), tr["q"].astype(np.float64), tr["hidden"].astype(np.float64)
n = len(x)
nxt = np.zeros(n, int)
for e, sl in episodes(tr):
    xs = x[sl]
    L = len(xs)
    nxt[sl] = [xs[min(L - 1, i + 20)] - xs[i] for i in range(L)]
stall = np.abs(nxt) < 12
best = q.argmax(1)
m = best == P
if ctx == "stalled":
    m &= stall
elif ctx == "progress":
    m &= ~stall
print(f"set: best=={ACT[P]} ({ctx}), n={m.sum()}; mean Q[{ACT[P]}]-Q[{ACT[Q]}] = {(q[m, P] - q[m, Q]).mean():.3f}; bias part {b9[P] - b9[Q]:.3f}")
d = W9[P] - W9[Q]
c = h[m] * d  # per-unit contribution
mc = c.mean(0)
o = np.argsort(-mc)
print("active units on average:", (h[m] > 0).sum(1).mean(), " total positive contrib", mc[mc > 0].sum(), "negative", mc[mc < 0].sum())
print("top units pushing P over Q: unit, mean contrib, mean h in set, mean h elsewhere, frac active in set, dW")
other = ~m
for u in o[:15]:
    print(f"  {u:3d} {mc[u]:7.3f} h_set {h[m, u].mean():6.2f} h_else {h[other, u].mean():6.2f} act {(h[m, u] > 0).mean():.2f} dW {d[u]:6.3f}")
print("top units pushing Q over P:")
for u in o[::-1][:15]:
    print(f"  {u:3d} {mc[u]:7.3f} h_set {h[m, u].mean():6.2f} h_else {h[other, u].mean():6.2f} act {(h[m, u] > 0).mean():.2f} dW {d[u]:6.3f}")
