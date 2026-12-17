"""(1) One-sided Fisher exact tests (hypergeometric, numpy only) for the braking contrast of p15 (unique trajectories,
base walk-backs excluded): network hops 11/22 vs 1/22; network-caused hop+F2 deaths 6/22 vs 0/22.
(2) Coverage of the candidates (exact Q saved by p21_replay.py as cq_<name>_CCC.npy): step-3 greedy-Left rows
on/over pipe 4 (TARGET: x 898-965, feet <= 66, before the pipe-4 landing), on/over pipe 3 (P3: x 736-897, feet <= 66)
and elsewhere, and how many of them the candidate turns into non-Left.
Usage: python p28_coverage.py NAME [NAME ...]   (e.g. cand_nobrake cand_nobrake2)
"""
import sys
from math import comb

import numpy as np

from p1lib import HERE, CALLS, cache, load, HOLDS_L


def fisher_one_sided(a, n1, b, n2):
    """P(X >= a) for X ~ Hypergeom(total n1+n2, successes a+b, draws n1)."""
    K, N = a + b, n1 + n2
    return sum(comb(K, k) * comb(N - K, n1 - k) for k in range(a, min(K, n1) + 1)) / comb(N, n1)


print(f"network hops after >= 2 brakes 11/22 vs <= 1 brake 1/22: one-sided p = {fisher_one_sided(11, 22, 1, 22):.4f}")
print(f"network hop+F2 deaths 6/22 vs 0/22: one-sided p = {fisher_one_sided(6, 22, 0, 22):.4f}")
zz = np.load(HERE / "zones.npz")
for name in sys.argv[1:]:
    tot = np.zeros((3, 2), int)
    for call in CALLS:
        c = cache(call)
        res, tr, z = load(call)
        rows = c["rows"]
        qc = np.load(HERE / f"cq_{name}_{call:03d}.npy")
        g3, gc = c["q"].argmax(1), qc.argmax(1)
        rnd = tr["random"][rows].astype(bool)
        xb = tr["x_before"][rows]
        rb = z["mario_row_bottom"][rows]
        pz = zz[f"zone_{call}"][rows]
        left = HOLDS_L[g3] & ~rnd
        air = (rb >= 0) & (rb <= 66)
        sets = [left & (xb >= 898) & (xb <= 965) & air & np.isin(pz, [0, 1]),
                left & (xb >= 736) & (xb < 898) & air,
                left & ~((xb >= 736) & (xb <= 965) & air)]
        for k, s in enumerate(sets):
            tot[k] += (s.sum(), (s & ~HOLDS_L[gc]).sum())
    print(f"{name}: TARGET (pipe 4) {tot[0, 1]}/{tot[0, 0]} vetoed; pipe 3 {tot[1, 1]}/{tot[1, 0]}; "
          f"all other greedy-Left rows {tot[2, 1]}/{tot[2, 0]}")
