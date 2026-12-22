"""Hidden units that are 'pure' for a motion class: P(class | unit active above a threshold)."""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); rows, keepidx = z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
t, _ = load_trace(0); w = load_w()
H = t["hidden"][keepidx]
cj = np.load("work/cj.npy")
th = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
A = H > th
n_act = A[ok].sum(0)
d32 = rows[:, 3] - rows[:, 2]
for name, m in [("rise", rise), ("fall", fall), ("still-ground", sg)]:
    prec = (A & m[:, None]).sum(0) / np.maximum(n_act, 1)
    rec = (A & m[:, None]).sum(0) / m.sum()
    cand = np.flatnonzero((n_act >= 25))
    o = cand[np.argsort(-prec[cand])][:28]
    print(f"\n== units most specific to {name} (threshold {th}); precision = P({name} | active)")
    for u in o:
        print(f"  unit {u:3d} precision {prec[u]:.2f} recall {rec[u]:.2f} n_active {n_act[u]:4d} cj {cj[u]:+.2f} | P(active| fall {A[fall, u].mean():.2f} rise {A[rise, u].mean():.2f} still-g {A[sg, u].mean():.2f} still-a {A[sa, u].mean():.2f}) mean act when active {H[A[:, u], u].mean():.2f}")
    # union recall of the top-k by precision (k = 5, 10, 15, 20) with precision >= 0.85
    good = [u for u in o if prec[u] >= 0.85]
    for k in (3, 6, 10, 15, 20, len(good)):
        g = good[:k]
        if not g: continue
        un = A[:, g].any(1)
        print(f"   union of top {len(g)} (precision>=0.85): fires in fall {un[fall].mean():.3f} rise {un[rise].mean():.3f} still-g {un[sg].mean():.3f} still-a {un[sa].mean():.3f}")
