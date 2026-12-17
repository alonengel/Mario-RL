"""Threshold and push-size statistics for the two copies (exact cache, both calls).
189-copy (P2OUT): coverage of the pit-2 outer run-up rows (x 1262-1340) vs rows outside the pit-2 run-up, for several T;
  and, for each T, the push delta needed at the regular pit-2 take-offs (must stay A) and the outer-zone A rows.
37-copy (EDGE): for every row where the copy is active, the left-preference margin
  (max Q over left actions - max Q over non-left actions) / copy = delta needed to remove Left.
Usage: python thresholds.py"""
import numpy as np
from pitlib import load, HERE, HOLDS_A, HOLDS_L, SHORT

P, Q, X, RB, INFO = [], [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows = c["rows"]
    P.append(c["pre"])
    Q.append(c["Q"].astype(np.float64))
    X.append(tr["x_before"][rows])
    RB.append(z["mario_row_bottom"][rows])
    INFO += [(call, tr["episode"][i], tr["step"][i]) for i in rows]
P, Q, X, RB = (np.concatenate(a) for a in (P, Q, X, RB))
g = Q.argmax(1)
outer = (X >= 1262) & (X < 1340)
other = ~((X >= 1240) & (X < 1440))
print("189-copy: rows active (pre189 > T)")
for T in (18, 20, 22, 24):
    a = P[:, 189] > T
    ao = a & outer
    print(f"  T {T}: pit-2 outer rows {ao.sum()}/{outer.sum()}  (A-greedy there: {(ao & HOLDS_A[g]).sum()}/{(outer & HOLDS_A[g]).sum()})"
          f" | outside the pit-2 run-up: {(a & other).sum()}/{other.sum()} rows, A-greedy among them {(a & other & HOLDS_A[g]).sum()}")
T = 20.0
cp = np.maximum(P[:, 189] - T, 0)
need = (Q.max(1) - Q[:, 3]) / np.where(cp > 0, cp, np.nan)        # delta to make R+B greedy
m = outer & HOLDS_A[g] & (cp > 0)
print(f"\nT=20: outer-zone A-greedy rows with active copy: {m.sum()}; delta needed to make R+B greedy: "
      f"quantiles 25/50/75/90 = {np.nanpercentile(need[m], [25, 50, 75, 90]).round(3).tolist()}")
for i in np.flatnonzero(m):
    print(f"    c{INFO[i][0]} ep{INFO[i][1]} s{INFO[i][2]} x {X[i]} feet {RB[i]} greedy {SHORT[g[i]]} copy {cp[i]:.2f} need {need[i]:.3f}")
m2 = other & (cp > 0) & HOLDS_A[g]
print(f"outside the pit-2 run-up, A-greedy rows with active copy: {m2.sum()}; delta needed:")
for i in np.flatnonzero(m2):
    print(f"    c{INFO[i][0]} ep{INFO[i][1]} s{INFO[i][2]} x {X[i]} feet {RB[i]} greedy {SHORT[g[i]]} copy {cp[i]:.2f} need {need[i]:.3f}")
print("\n37-copy (T=16.5): rows with active copy, left-preference margin / copy")
cp = np.maximum(P[:, 37] - 16.5, 0)
for i in np.flatnonzero(cp > 0):
    ml = Q[i][HOLDS_L].max() - Q[i][~HOLDS_L].max()
    print(f"    c{INFO[i][0]} ep{INFO[i][1]} s{INFO[i][2]} x {X[i]} feet {RB[i]} greedy {SHORT[g[i]]} copy {cp[i]:.2f} "
          f"left margin {ml:+.2f} -> delta needed {max(ml, 0) / cp[i]:.3f}")
