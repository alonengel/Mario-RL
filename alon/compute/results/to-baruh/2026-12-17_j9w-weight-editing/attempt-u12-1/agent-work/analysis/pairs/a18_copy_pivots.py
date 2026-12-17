"""Where do the step-1/2 copy units (0 = C1, 1 = P2OUT, 2 = EDGE, 7 = E1t, 10 = L139a) act in the post-pit-2 pair zone
(x 1424-1545) and at the gap-3-4 Goombas (x 760-860)? Lists rows where the unit is active, its push, and whether the
step-2 greedy would differ without it.
Usage: python work/analysis/pairs/a18_copy_pivots.py"""
import numpy as np
from pairlib import load, short, step2, HERE

w = step2()
W9 = w["9.weight"]
for call in range(4):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows, q, h = c["rows"], c["q"], c["h"]
    x = tr["x_before"][rows]
    for u in (0, 1, 2, 7, 10):
        for lo, hi, name in ((1424, 1545, "PAIR"), (760, 860, "G34")):
            m = np.flatnonzero((h[:, u] > 0) & (x >= lo) & (x < hi))
            if not len(m):
                continue
            q_wo = q[m] - h[m, u][:, None] * W9[:, u][None, :]
            dec = q_wo.argmax(1) != q[m].argmax(1)
            print(f"call {call} unit {u:2d} {name}: active {len(m)} rows, decides {dec.sum()}: " + "; ".join(
                f"e{tr['episode'][rows[p]]} s{tr['step'][rows[p]]} x{x[p]} h{h[p, u]:.1f} {short(q_wo[k].argmax())}->{short(q[p].argmax())}"
                for k, p in enumerate(m) if dec[k]))
