"""Which units make the network press A while Mario falls? contribution = activation * (mean W8 of A-actions - mean W8 of the others)."""
import numpy as np

from feat import labels
from lib import load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w = dict(np.load("base.npz"))
W8, b8 = w["8.weight"], w["8.bias"]
f, valid, L, since, rk, stand, prel, prel2, t = setup(0)
h, q = t["hidden"], t["q"]
non = (h > 0.05).sum(1)
ok = valid & L["ok"] & (non >= 20)
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
dA = W8[A].mean(0) - W8[N].mean(0)
print("bias contrast (A - nonA):", b8[A].mean() - b8[N].mean())
fall = ok & (since >= 1) & ~L["below"]
rise = ok & (rk >= 0)
st = ok & stand
con = h * dA  # (n, 512)
for name, m in (("falling / apex (in air, not rising)", fall), ("rising", rise), ("standing", st)):
    tot = con[m].sum(1)
    print(f"\n{name}: n={m.sum()}  sum of contributions pct[5,25,50,75,95] {np.percentile(tot, [5, 25, 50, 75, 95])}")
    mean, sd = con[m].mean(0), con[m].std(0)
    order = np.argsort(-np.abs(mean))[:14]
    print("   largest mean contributions: " + "  ".join(f"u{u}:{mean[u]:+.2f}(sd {sd[u]:.2f})" for u in order))
    order = np.argsort(-sd)[:14]
    print("   largest spread:             " + "  ".join(f"u{u}:{mean[u]:+.2f}(sd {sd[u]:.2f})" for u in order))
