"""Offline evaluation of: SEQ (sequencing variant), E2+E1c combined, T1 at its minimal size."""
import numpy as np
import evalx as E
from syn_common import NAMES, HAS_A

W9 = E.W9b
# category mean gaps used to size SEQ (printed for transparency)
for k in ("LOW base settled(G k>=3)", "LOW edge x600-640", "LOW edge x800-830", "LOW base airborne", "LOW base first G (k0-2)"):
    s = E.CATS[k]
    q = E.Q0[s]
    print(f"{k:26s} RAB-RB {np.mean(q[:,4]-q[:,3]):6.2f}  RB-max {np.mean(q[:,3]-q.max(1)):6.2f}  RAB-max {np.mean(q[:,4]-q.max(1)):6.2f}  "
          f"h463 {E.H[s,463].mean():5.1f} h379 {E.H[s,379].mean():5.1f} h322 {E.H[s,322].mean():5.1f}")

# SEQ: common LOW bonus via u322 for RB and RAB (c=0.25); differential RAB-RB = 0.231*h463 - 0.15*h379 (split evenly)
dw = np.zeros_like(W9)
dw[3, 322] += 0.25; dw[4, 322] += 0.25
dw[4, 463] += 0.1155; dw[3, 463] -= 0.1155
dw[4, 379] -= 0.075; dw[3, 379] += 0.075
Qs = E.new_q(dw)
A1 = E.report("SEQ (6 weights: u322 common, u463/u379 differential)", Qs, show_high=30)
# near-tie check at the settled base: RAB-RB distribution
s = E.CATS["LOW base settled(G k>=3)"]
d = Qs[s, 4] - Qs[s, 3]
print("  SEQ settled base: RAB-RB percentiles p10/p50/p90", np.round(np.percentile(d, [10, 50, 90]), 2),
      " top-2 are {RB,RAB} in", np.mean(np.isin(np.argsort(-Qs[s], 1)[:, :2], [3, 4]).all(1)).round(2))
for k in ("LOW edge x600-640", "LOW edge x800-830", "LOW base airborne", "LOW base first G (k0-2)", "MID at base (|d|<=6)"):
    s = E.CATS[k]
    d = Qs[s, 4] - Qs[s, 3]
    print(f"  SEQ {k:24s} RAB-RB p10/p50/p90 {np.round(np.percentile(d, [10, 50, 90]), 2)}")
rising = E.mid & (np.abs(E.dnext) <= 10) & (E.ph == 1)
print("  SEQ MID rising at base: RAB-RB base p10/p50", np.round(np.percentile(E.Q0[rising, 4] - E.Q0[rising, 3], [10, 50]), 2),
      " new p10/p50", np.round(np.percentile(Qs[rising, 4] - Qs[rising, 3], [10, 50]), 2),
      " argmax A-action base/new", HAS_A[E.A0[rising]].mean().round(2), HAS_A[A1[rising]].mean().round(2))

# E2 + E1c combined
dw = np.zeros_like(W9)
dw[4, 122] = -0.18
for u in (349, 367):
    dw[4, u] = W9[:, u].mean() - W9[4, u]
E.report("E2+E1c combined", E.new_q(dw), show_high=0)

# T1 minimal: W9[4,153] += 0.10 (just above the largest needed threshold 0.092, ep 13)
dw = np.zeros_like(W9); dw[4, 153] = 0.10
Qt = E.new_q(dw)
A1 = E.report("T1 W9[4,153] += 0.10", Qt, show_high=0)
ch = A1 != E.A0
for lab, p in (("G", 0), ("U", 1), ("D", 2)):
    s = ch & (E.ph == p) & ~E.low
    newA = HAS_A[A1[s]] & ~HAS_A[E.A0[s]]
    print(f"  T1 non-LOW {lab}: changed {s.sum()}, of which non-A -> A-action {newA.sum()} (prev A held: {(newA & E.prevA[s]).sum()})")
