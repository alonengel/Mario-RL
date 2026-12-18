"""Can a single linear read-out of the conv features (a sum of existing 7.weight rows) track the value estimate?
V_S = sum over units u in S of m_u * preactivation_u, with m_u = mean over actions of 9.weight[:, u].
Statistics only (no fitting): compare V_S with the true mean Q on recorded states.  a20 CALL"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, episodes

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = int(sys.argv[1])
tr, res = load_call(call)
w = load_w()
idx, st = stacks(tr)
f = feats(w, st).astype(np.float64)
W7, b7, W9, b9 = (w[k].astype(np.float64) for k in ("7.weight", "7.bias", "9.weight", "9.bias"))
pre = f @ W7.T + b7
h = np.maximum(pre, 0)
q_true = tr["q"][idx].astype(np.float64)
m = W9.mean(0)
qbar = h @ m + b9.mean()  # mean Q of the base network on these states
hrec = tr["hidden"][idx].astype(np.float64)
print("check: recomputed hidden vs recorded, max abs diff", np.abs(h - hrec).max())
nact = (h > 0).sum(1)
dense = nact >= 30
ever = np.flatnonzero((h > 0).any(0))
fa_dense = (h[dense] > 0).mean(0)
print("ever-active units:", len(ever))
sets = {
    "all ever-active": ever,
    "active in >=99% of dense states": np.flatnonzero(fa_dense >= 0.99),
    "active in >=95% of dense states": np.flatnonzero(fa_dense >= 0.95),
    "active in >=80% of dense states": np.flatnonzero(fa_dense >= 0.80),
}
qs = [0.05, 0.25, 0.5, 0.75, 0.95]
for name, S in sets.items():
    V = pre[:, S] @ m[S] + b9.mean()
    err = V - qbar
    print(f"\n{name}: {len(S)} units")
    for lo, hi in ((-50, 10), (10, 25), (25, 40), (40, 55), (55, 70), (70, 90), (90, 200)):
        sel = (qbar >= lo) & (qbar < hi)
        if sel.sum():
            print(f"   true mean Q in [{lo},{hi}): n={sel.sum():5d}  V_S quantiles {np.quantile(V[sel], qs)}  error quantiles {np.quantile(err[sel], qs)}")
np.save("work/pre_call%d.npy" % call, pre[:, ever].astype(np.float32))
np.save("work/ever_units.npy", ever)
print("\nunits active in >=95% of dense states:", sets["active in >=95% of dense states"].tolist())
print("their m (mean output weight):", m[sets["active in >=95% of dense states"]])
