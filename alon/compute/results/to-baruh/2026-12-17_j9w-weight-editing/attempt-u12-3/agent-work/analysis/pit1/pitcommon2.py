"""Exact hidden / Q for both calls + region labels, merged into one table for unit analysis.
H(call) -> dict(rows, h (n,512) float64, q (n,12), W9, b9) for all rebuilt rows of a call."""
import numpy as np

from pitcommon import HERE, ROOT, load_weights, weights


def H(call):
    if call == 1:
        z = np.load(HERE / "hid_c1.npz")
        w = weights(1)
    else:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        w = load_weights(ROOT / "base.npz")
    rows, h = z["rows"], z["h"].astype(np.float64)
    W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
    q = h @ W9.T + b9
    return dict(rows=rows, h=h, q=q, W9=W9, b9=b9, pos={int(r): j for j, r in enumerate(rows)})


def contrib(Hc, row, a, b):
    """per-unit contribution to Q[a] - Q[b] at trace row `row`, and the bias part."""
    j = Hc["pos"][int(row)]
    c = Hc["h"][j] * (Hc["W9"][a] - Hc["W9"][b])
    return c, Hc["b9"][a] - Hc["b9"][b]
