"""Pair lever via one unit: W9[3,u] += c, W9[4,u] -= c on top of REF. Effects by phase (calls 0/1 labels) and by
x region (calls 0, 1, 2), counting A-releases / press removals / A-presses at critical places.
python lever_regions.py REF.npz UNIT C"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace, load_weights, run_forward

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
ref = load_weights(sys.argv[1])
u, c = int(sys.argv[2]), float(sys.argv[3])
base = load_weights(ROOT / "base.npz")
W = ref["9.weight"].astype(np.float64).copy()
W[3, u] += c
W[4, u] -= c
REG = [("start <200", 0, 200), ("first goomba 200-345", 200, 345), ("pipe1-2 345-600", 345, 600),
       ("pipe2-3 600-740", 600, 740), ("goomba pair 740-900", 740, 900), ("pit1 900-1140", 900, 1140),
       ("bricks 1140-1300", 1140, 1300), ("pit2 1300-1450", 1300, 1450), ("late >1450", 1450, 4000)]
labels = {0: "work/analysis/jump-phase/labels.npz", 1: "work/analysis/landing-detector/labels001.npz"}
for call in (0, 1, 2):
    t, _ = load_trace(call)
    rows, _, h = run_forward(base, t)
    h = h.astype(np.float64)
    q0 = h @ ref["9.weight"].T.astype(np.float64) + ref["9.bias"]
    q1 = h @ W.T + ref["9.bias"]
    a0, a1 = q0.argmax(1), q1.argmax(1)
    ep, act, x = t["episode"][rows], t["action"], t["x_before"][rows]
    prevA = np.array([bool(HAS_A[act[r - 1]]) if r > 0 and t["episode"][r - 1] == t["episode"][r] else False for r in rows])
    ch = a0 != a1
    print(f"=== call {call}: {ch.sum()} changed rows; games changed {len(set(ep[ch]))}")
    for name, lo, hi in REG:
        m = (x >= lo) & (x < hi)
        rel = (ch & m & prevA & HAS_A[a0] & ~HAS_A[a1]).sum()     # A held, now released
        prem = (ch & m & ~prevA & HAS_A[a0] & ~HAS_A[a1]).sum()   # a fresh press removed (delayed)
        other = (ch & m).sum() - rel - prem
        print(f"  {name:22s} rows {m.sum():5d} | release added {rel:3d} | fresh press removed {prem:3d} | other {other:3d}")
    if call in labels:
        lab = np.load(ROOT / labels[call])
        ph = lab["phase"][rows]
        asc = np.zeros(len(rows), int)
        for i in range(len(rows)):
            if ph[i] == 1:
                asc[i] = asc[i - 1] + 1 if i > 0 and ep[i - 1] == ep[i] and ph[i - 1] == 1 else 1
        hold = HAS_A[a0] & (q0.max(1) > 20)
        for name, m in (("GROUND", ph == 0), ("UP asc1-2", (ph == 1) & (asc <= 2)), ("UP asc3+", (ph == 1) & (asc >= 3)),
                        ("DOWN", ph == 2)):
            s = hold & m
            if s.any():
                print(f"    phase {name:10s}: A-choices released {(~HAS_A[a1[s]]).mean():.3f} of {s.sum()}")
