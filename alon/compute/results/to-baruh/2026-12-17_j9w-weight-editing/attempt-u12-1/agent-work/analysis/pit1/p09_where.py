"""Where does unit U exceed threshold T? All valid rows of calls 0-4 (live-unit pre-activations are network independent).

Usage: python p09_where.py U T [U T ...]
For each (U, T): count of rows above T by zone (pit-1 zones from zones.npz) and, for zone 0 (outside the pit-1
approach), by x bin of 50 px with ground (feet 70-74) / air split, plus the share of those rows whose step-3 greedy
action holds A, and the step-3 a_pref quartiles there.
"""
import sys

import numpy as np

from p1lib import HERE, CALLS, cache, load, HOLDS_A, apref

args = sys.argv[1:]
pairs = [(int(args[i]), float(args[i + 1])) for i in range(0, len(args), 2)]
zz = np.load(HERE / "zones.npz")
P, Z, X, RB, Q, C = [], [], [], [], [], []
for call in CALLS:
    c = cache(call)
    res, tr, z = load(call)
    P.append(c["pre"])
    Z.append(zz[f"zone_{call}"][c["rows"]])
    X.append(tr["x_before"][c["rows"]])
    RB.append(z["mario_row_bottom"][c["rows"]])
    Q.append(c["q"])
    C.append(np.full(len(c["rows"]), call))
P, Z, X, RB, Q, C = (np.concatenate(a) for a in (P, Z, X, RB, Q, C))
g = Q.argmax(1)
ap = apref(Q)
names = ["other", "DESC", "LAND", "HOP", "RUN", "LJTO", "LJASC", "HOPAIR", "F2GND", "P1AIR"]
for u, T in pairs:
    p = P[:, u]
    above = p > T
    print(f"\n=== unit {u} > {T}: {above.sum()} rows of {len(p)}; by zone: " +
          ", ".join(f"{names[k]} {int((above & (Z == k)).sum())}/{int((Z == k).sum())}" for k in range(10)))
    sel = above & (Z == 0)
    if not sel.any():
        continue
    bins = (X[sel] // 50) * 50
    for b in np.unique(bins):
        mb = sel.copy()
        mb[sel] = bins == b
        gnd = mb & (RB >= 70) & (RB <= 74)
        air = mb & ~((RB >= 70) & (RB <= 74))
        holdsA = HOLDS_A[g[mb]].mean()
        print(f"  x {b:4d}-{b + 49:4d}: {mb.sum():4d} rows (ground {gnd.sum():4d}, air {air.sum():4d}); greedy A {holdsA * 100:5.1f} %; "
              f"a_pref q25/50/75 {np.quantile(ap[mb], 0.25):+.2f} {np.median(ap[mb]):+.2f} {np.quantile(ap[mb], 0.75):+.2f}; "
              f"max pre {p[mb].max():.2f}; calls {sorted(set(C[mb].tolist()))}")
