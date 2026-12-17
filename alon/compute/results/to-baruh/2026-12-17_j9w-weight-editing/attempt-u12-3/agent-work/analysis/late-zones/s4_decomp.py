"""Per-unit decomposition of Q differences at chosen rows of call 001 (exact hidden, call-001 weights = try1).
usage: python s4_decomp.py EP:POS[:POS2] ... [--a ACT] [--b ACT] [--top N]
For each row: D = Q[a] - Q[b] (default a = argmax, b = R+A+B) = sum_u h_u (W9[a,u] - W9[b,u]) + (b9[a] - b9[b]).
Prints the largest positive and negative unit terms. For a range POS:POS2 it averages the terms over the rows."""
import sys

import numpy as np

from lz_common import HERE, ROOT, NAMES, SHORT, exact_hidden, load_trace, load_weights, ep_rows

argv = sys.argv[1:]
A_ACT = None
B_ACT = 4
TOP = 10
if "--a" in argv:
    i = argv.index("--a"); A_ACT = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
if "--b" in argv:
    i = argv.index("--b"); B_ACT = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
if "--top" in argv:
    i = argv.index("--top"); TOP = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
t, _ = load_trace(1)
rows, h, q = exact_hidden(1)
pos_of = {r: j for j, r in enumerate(rows)}
w = load_weights(ROOT / "log/calls/001/weights.npz")
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
for spec in argv:
    parts = list(map(int, spec.split(":")))
    e, p0 = parts[0], parts[1]
    p1 = parts[2] if len(parts) > 2 else p0
    rr = ep_rows(t, e)
    js = [pos_of[rr[p]] for p in range(p0, p1 + 1) if rr[p] in pos_of]
    H = h[js].astype(np.float64)
    Q = q[js].astype(np.float64)
    a = A_ACT if A_ACT is not None else int(np.bincount(Q.argmax(1), minlength=12).argmax())
    b = B_ACT
    terms = H * (W9[a] - W9[b])  # (n, 512)
    mt = terms.mean(0)
    D = (Q[:, a] - Q[:, b]).mean()
    print(f"\n### ep {e} pos {p0}-{p1} (n={len(js)}, x {t['x_before'][rr[p0]]}-{t['x_before'][rr[p1]]}): "
          f"D = Q[{NAMES[a]}] - Q[{NAMES[b]}] = {D:+.2f}  (bias part {b9[a] - b9[b]:+.2f})")
    o = np.argsort(-mt)
    print("  for " + NAMES[a] + ": " + ", ".join(f"u{u} {mt[u]:+.2f} (h {H[:, u].mean():.1f}, dW {W9[a, u] - W9[b, u]:+.3f})"
                                              for u in o[:TOP] if mt[u] > 0.05))
    print("  for " + NAMES[b] + ": " + ", ".join(f"u{u} {mt[u]:+.2f} (h {H[:, u].mean():.1f}, dW {W9[a, u] - W9[b, u]:+.3f})"
                                              for u in o[::-1][:TOP] if mt[u] < -0.05))
