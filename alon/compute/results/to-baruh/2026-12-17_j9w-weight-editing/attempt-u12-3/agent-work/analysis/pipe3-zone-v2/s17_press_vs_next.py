"""Unit changes from the press row k to press+1 (k+1) for the cut take-offs before pipe 3 (eps 1, 13, 23 at x 667/668)
and the held take-offs (call 000 ep 9 at 670, ep 21 at 688, ep 20 at 689; call 001 ep 16 at 681, ep 10 at 676).
Prints per unit h(k), h(k+1) and the contribution change to Q[RAB] - Q[noop] (try1 weights)."""
import numpy as np

from p3c import SHORT, load_trace, weights, exact_hidden

w = weights(1)
W9 = w["9.weight"].astype(np.float64)
diffw = W9[4] - W9[0]
CASES = [(1, 1, 60, "cut"), (1, 13, 57, "cut"), (1, 23, 69, "cut"), (0, 9, 63, "held"), (0, 21, 86, "held"), (0, 20, 80, "held"),
         (1, 16, 67, "held"), (1, 10, 102, "held")]
data = {}
for call in (0, 1):
    t, _ = load_trace(call)
    rows, h, q = exact_hidden(call)
    data[call] = (t, {r: j for j, r in enumerate(rows)}, h, q)
acc = {"cut": [], "held": []}
for call, e, p, kind in CASES:
    t, j_of, h, q = data[call]
    r = np.flatnonzero(t["episode"] == e)
    i0, i1 = r[p], r[p + 1]
    h0, h1 = h[j_of[i0]].astype(np.float64), h[j_of[i1]].astype(np.float64)
    q1 = h1 @ W9.T + w["9.bias"]
    q0 = h0 @ W9.T + w["9.bias"]
    dc = (h1 - h0) * diffw
    top = np.argsort(dc)[:6]
    print(f"c{call} e{e:2d} {kind:4s} press x {t['x_before'][i0]} ({SHORT[t['action'][i0]]}) -> x {t['x_before'][i1]} ({SHORT[t['action'][i1]]}): "
          f"RAB-noop {q0[4] - q0[0]:+.2f} -> {q1[4] - q1[0]:+.2f}; biggest drops: " + " ".join(f"u{u}:{dc[u]:+.2f}(h {h0[u]:.0f}->{h1[u]:.0f})" for u in top))
    acc[kind].append((h0, h1))
for kind in ("cut", "held"):
    H0 = np.mean([a for a, b in acc[kind]], 0)
    H1 = np.mean([b for a, b in acc[kind]], 0)
    print(f"\nmean over {kind}: units with |h(k+1)| or |h(k)| > 3:")
    us = np.flatnonzero((H0 > 3) | (H1 > 3))
    print("  " + " ".join(f"u{u}:{H0[u]:.0f}->{H1[u]:.0f}" for u in us))
