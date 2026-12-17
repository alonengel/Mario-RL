"""Overlap of 'want A' and 'want no A' gap states (unique rows, x 655..705) along single units and
camera-related quantities. want-A: RISE1, RISE2, LANDF, GNDF ; want-noA: FALL (any A state, h<=40), LANDH.
Prints, per unit, the activation quantiles of both sets and the best threshold's error count (for understanding)."""
import numpy as np

from common import HAS_A, ME, NETS, load_net, qfrom

d = np.load(ME / "unitclass.npz", allow_pickle=True)
w2 = load_net(NETS[2])
Z, X, H, C, P = d["Z"], d["X"], d["H"], d["C"], d["P"]
Q = qfrom(w2, Z)
dA = Q[:, HAS_A].max(1) - Q[:, ~HAS_A].max(1)
xs = (X >= 655) & (X <= 705)
wantA = xs & np.isin(C, ["RISE1", "RISE2", "LANDF", "GNDF"])
wantN = xs & (((C == "FALL") & (H <= 40)) | (C == "LANDH"))
print(f"want A n={wantA.sum()} (A-greedy now {100 * (dA[wantA] > 0).mean():.0f}%), want noA n={wantN.sum()} "
      f"(A-greedy now {100 * (dA[wantN] > 0).mean():.0f}%)")
res = []
for u in range(512):
    a, b = Z[wantA, u], Z[wantN, u]
    if max(a.max(), b.max()) <= 0:
        continue
    # minimal misclassification of a single threshold (either direction)
    vals = np.unique(np.r_[a, b])
    best = (1e9, None, None)
    for t in vals:
        e1 = (a < t).sum() + (b >= t).sum()   # A-states above t
        e2 = (a >= t).sum() + (b < t).sum()   # A-states below t
        if e1 < best[0]:
            best = (e1, t, ">=")
        if e2 < best[0]:
            best = (e2, t, "<")
    res.append((best[0], u, best[1], best[2], np.median(a), np.median(b)))
res.sort()
print("best single-unit separators (errors out of", wantA.sum() + wantN.sum(), "):")
for e, u, t, s, ma, mb in res[:12]:
    print(f"  unit {u:3d}: errors {e:3d}  wantA {s} {t:6.2f}   median wantA {ma:6.2f}  wantN {mb:6.2f}")
# x itself
a, b = X[wantA], X[wantN]
print("x  : wantA median", np.median(a), " wantN median", np.median(b))
print("h  : wantA median", np.nanmedian(H[wantA]), " wantN median", np.nanmedian(H[wantN]))
