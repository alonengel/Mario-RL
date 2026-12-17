import numpy as np, sys
sys.path.insert(0, "work")
from common import *

w = dict(np.load("base.npz"))
Hs, Xs, Qs = [], [], []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q, H = head(w, F)
    Hs.append(H[ok]); Xs.append(t["x_before"][ok]); Qs.append(Q[ok])
H, X, Q = np.concatenate(Hs), np.concatenate(Xs), np.concatenate(Qs)
early = (X >= 110) & (X < 200)
g1 = (X >= 225) & (X < 330)
rest = X >= 330
me, mg, mr = H[early].mean(0), H[g1].mean(0), H[rest].mean(0)
fe = (H[early] > 0).mean(0)
fg = (H[g1] > 0).mean(0)
fr = (H[rest] > 0).mean(0)
score = me - 3 * np.maximum(mg, mr)
o = np.argsort(-score)
print("units active at x 110-200 but not at x 225-330 or later (mean act early / goomba1 / rest ; frac active):")
for u in o[:15]:
    print(f"  u{u:3d} {me[u]:6.2f} {mg[u]:6.2f} {mr[u]:6.2f} ; {fe[u]:.2f} {fg[u]:.2f} {fr[u]:.2f}   W9 RAB-RB {w['9.weight'][4, u] - w['9.weight'][3, u]:6.3f}  RA-RB {w['9.weight'][2, u] - w['9.weight'][3, u]:6.3f}")
