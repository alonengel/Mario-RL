"""Split a Q difference into hidden-unit contributions (step 3, exact from cache3).
For each (call, game, step) row: d = Q[a] - Q[b] = sum_u h_u * (W9[a,u] - W9[b,u]) + (b9[a] - b9[b]).
With two rows (ROW1 -> ROW2) the change of d is split the same way. Prints the largest contributions.
Usage: python work/analysis/far/f11_decomp.py A B CALL EP STEP [CALL EP STEP]
       (A, B = action ids, e.g. 4 3 for RAB - RB)
"""
import sys
import numpy as np
from farlib import load, HERE, step, short

a, b = int(sys.argv[1]), int(sys.argv[2])
specs = [tuple(int(v) for v in sys.argv[3 + 3 * k: 6 + 3 * k]) for k in range((len(sys.argv) - 3) // 3)]
w3 = step(3)
W9, b9 = w3["9.weight"].astype(np.float64), w3["9.bias"].astype(np.float64)
col = W9[a] - W9[b]
hs = []
for call, e, s in specs:
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache3_{call:03d}.npz"))
    rows = c["rows"]
    i = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0]
    k = np.searchsorted(rows, i)
    assert rows[k] == i
    h = np.maximum(c["pre"][k].astype(np.float64), 0)
    q = h @ W9.T + b9
    print(f"c{call} e{e} s{s} x {tr['x_before'][i]}: Q[{short(a)}]-Q[{short(b)}] = {q[a] - q[b]:+.2f}; greedy {short(q.argmax())}; "
          f"feet {z['mario_row_bottom'][i]}")
    hs.append(h)
    contrib = h * col
    order = np.argsort(-np.abs(contrib))[:14]
    print("   top: " + ", ".join(f"u{u} {contrib[u]:+.2f} (h {h[u]:.1f})" for u in order))
if len(hs) == 2:
    dc = (hs[1] - hs[0]) * col
    order = np.argsort(-np.abs(dc))[:16]
    print(f"change {specs[0]} -> {specs[1]}: {dc.sum():+.2f}")
    print("   top: " + ", ".join(f"u{u} {dc[u]:+.2f} (h {hs[0][u]:.1f}->{hs[1][u]:.1f})" for u in order))
