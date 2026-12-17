"""Pair shift R+A+B -> R+B by delta (b9[4] -= d/2, b9[3] += d/2) on top of a reference network: flips by jump phase
on call 001 (ported labels) and call 000 (labels). Ascent index = position in the current UP run.
python pairshift_phase.py REF.npz DELTA"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace, load_weights, run_forward

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
ref = load_weights(sys.argv[1])
d = float(sys.argv[2])
base = load_weights(ROOT / "base.npz")
for call, lp in ((0, "work/analysis/jump-phase/labels.npz"), (1, "work/analysis/landing-detector/labels001.npz")):
    t, _ = load_trace(call)
    lab = np.load(ROOT / lp)
    ph_all, land_all = lab["phase"], lab["land"]
    rows, _, h = run_forward(base, t)
    h = h.astype(np.float64)
    q0 = h @ ref["9.weight"].T.astype(np.float64) + ref["9.bias"]
    q1 = q0.copy()
    q1[:, 4] -= d / 2
    q1[:, 3] += d / 2
    a0, a1 = q0.argmax(1), q1.argmax(1)
    qmax = q0.max(1)
    ph, land = ph_all[rows], land_all[rows]
    ep = t["episode"][rows]
    # ascent index
    asc = np.zeros(len(rows), int)
    for i in range(len(rows)):
        if ph[i] == 1:
            asc[i] = asc[i - 1] + 1 if i > 0 and ep[i - 1] == ep[i] and ph[i - 1] == 1 else 1
    hi = qmax > 20
    chosenA = HAS_A[a0]
    print(f"=== call {call}, delta {d}: rows with Qmax>20 whose reference action holds A, fraction that now release")
    for name, m in (("GROUND", ph == 0), ("UP asc 1", (ph == 1) & (asc == 1)), ("UP asc 2", (ph == 1) & (asc == 2)),
                    ("UP asc 3", (ph == 1) & (asc == 3)), ("UP asc 4-6", (ph == 1) & (asc >= 4) & (asc <= 6)),
                    ("UP asc 7+", (ph == 1) & (asc >= 7)), ("DOWN", ph == 2), ("LAND", land)):
        s = hi & m & chosenA
        if s.any():
            rel = ~HAS_A[a1[s]]
            print(f"  {name:10s} n={s.sum():4d}  released {rel.mean():.2f}")
    s = hi & ~chosenA
    print(f"  non-A choices that become A-actions: {(HAS_A[a1[s]]).sum()} of {s.sum()}")
    ch = a0 != a1
    print(f"  all rows changed: {ch.sum()} / {len(rows)}; transitions:",
          dict(sorted({f'{NAMES[o]}->{NAMES[n]}': int(((a0 == o) & (a1 == n)).sum()) for o, n in zip(a0[ch], a1[ch])}.items(), key=lambda kv: -kv[1])[:8]))
