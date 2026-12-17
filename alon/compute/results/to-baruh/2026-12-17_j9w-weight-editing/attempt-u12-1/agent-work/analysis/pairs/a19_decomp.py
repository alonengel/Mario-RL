"""Decompose Q[A1] - Q[A2] (step 2) into unit contributions h_u * (W9[A1,u] - W9[A2,u]) and compare two row sets of the
post-pit-2 zone (ground, A released): NEAR (dc1 in [DLO, DHI]) vs FAR (dc1 >= 60). Shows the units whose contribution
changes most between FAR and NEAR (what the network 'sees' of the approaching pair), with their mean activations.
Usage: python work/analysis/pairs/a19_decomp.py A1 A2 [DLO DHI]"""
import sys
import numpy as np
from pairrows import pair_rows
from pairlib import step2, short

a1, a2 = int(sys.argv[1]), int(sys.argv[2])
DLO = float(sys.argv[3]) if len(sys.argv) > 3 else 20
DHI = float(sys.argv[4]) if len(sys.argv) > 4 else 45
W9 = step2()["9.weight"]
P = [pair_rows(c, zone_only=True) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
h, zone, gnd, aheld, dc1, q = cat("h"), cat("zone"), cat("gnd"), cat("aheld"), cat("dc1"), cat("q")
base = (zone == "PAIR") & gnd & (aheld == 0)
near = base & (dc1 >= DLO) & (dc1 <= DHI)
far = base & (dc1 >= 60)
d = W9[a1] - W9[a2]
cn = (h[near] * d).mean(0)
cf = (h[far] * d).mean(0)
print(f"Q[{short(a1)}]-Q[{short(a2)}]: NEAR ({near.sum()} rows) {(q[near, a1] - q[near, a2]).mean():+.2f}, "
      f"FAR ({far.sum()} rows) {(q[far, a1] - q[far, a2]).mean():+.2f}")
order = np.argsort(-np.abs(cn - cf))
print(" unit | contrib FAR  NEAR  change | mean h FAR NEAR | W9 diff")
for u in order[:16]:
    print(f" {u:4d} | {cf[u]:+7.2f} {cn[u]:+7.2f} {cn[u] - cf[u]:+7.2f} | {h[far, u].mean():6.1f} {h[near, u].mean():6.1f} | {d[u]:+.3f}")
