"""Contrast two groups of decisions: per-unit contribution to Q[a] - Q[b] (call-001 weights), group means, and the
units whose contribution differs most between the groups. Rows are given as CALL:EP:X (first row of that episode at
that x_before). usage: python s9_contrast.py A B "G1 rows" "G2 rows"   (rows separated by spaces)"""
import sys

import numpy as np

from lz_common import ROOT, NAMES, exact_hidden, load_trace, load_weights

a, b = int(sys.argv[1]), int(sys.argv[2])
w = load_weights(ROOT / "log/calls/001/weights.npz")
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
data = {}
for call in (0, 1):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h = z["rows"], z["h"]
    else:
        rows, h, _ = exact_hidden(1)
    data[call] = (t, {r: j for j, r in enumerate(rows)}, h)


def get(spec):
    c, e, x = map(int, spec.split(":"))
    t, pos_of, h = data[c]
    cand = np.flatnonzero((t["episode"] == e) & (t["x_before"] == x))
    r = [r for r in cand if r in pos_of][0]
    hh = h[pos_of[r]].astype(np.float64)
    return hh, NAMES[t["action"][r]]


groups = []
for g in sys.argv[3:5]:
    hs, acts = zip(*[get(s) for s in g.split()])
    H = np.array(hs)
    T = H * (W9[a] - W9[b])
    D = T.sum(1) + b9[a] - b9[b]
    groups.append((H, T, D, acts))
    print(f"group {g!r}: actions {acts}; D = Q[{NAMES[a]}] - Q[{NAMES[b]}] (call-001 weights): "
          + " ".join(f"{d:+.2f}" for d in D))
d = groups[0][1].mean(0) - groups[1][1].mean(0)
o = np.argsort(-np.abs(d))
print(f"\nunits whose contribution to Q[{NAMES[a]}]-Q[{NAMES[b]}] differs most (G1 mean - G2 mean):")
for u in o[:14]:
    print(f"  u{u:<4d} diff {d[u]:+6.2f} | G1 h {groups[0][0][:, u].mean():5.1f} term {groups[0][1][:, u].mean():+6.2f} | "
          f"G2 h {groups[1][0][:, u].mean():5.1f} term {groups[1][1][:, u].mean():+6.2f} | dW {W9[a, u] - W9[b, u]:+.3f}")
