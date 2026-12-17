"""Compact per-episode sequences around pipe 2 -> pipe 3: tokens step:x:h:action (* random, ^ = A press edge,
v = A release edge). Segment: from the last decision with x < XS before first reaching x >= 600, until x >= 780
or the end of the episode (truncated after 30 tokens at a standstill).
python compact.py CALL [EPS]"""
import sys

import numpy as np

from common import HAS_A, ME, SHORT, load_call

c = int(sys.argv[1])
d = load_call(c, feat=False)
tr = np.load(ME / f"track{c:03d}.npz")
ep, st, x, a, rnd = d["episode"], d["step"], d["x_before"].astype(int), d["action"], d["random"]
h = tr["height"]
eps = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else sorted(set(ep.tolist()))
XS = 540
for e in eps:
    m = np.flatnonzero(ep == e)
    reach = np.flatnonzero(x[m] >= 600)
    if len(reach) == 0:
        print(f"ep {e:2d}: never reaches x 600 (max {x[m].max()})")
        continue
    k600 = reach[0]
    before = np.flatnonzero(x[m][:k600] < XS)
    k0 = before[-1] if len(before) else 0
    after = np.flatnonzero(x[m][k0:] >= 780)
    k1 = k0 + after[0] if len(after) else len(m) - 1
    toks = []
    still = 0
    for k in range(k0, k1 + 1):
        i = m[k]
        pa = HAS_A[a[m[k - 1]]] if k > 0 else False
        edge = "^" if (HAS_A[a[i]] and not pa) else ("v" if (pa and not HAS_A[a[i]]) else "")
        hs = "?" if not np.isfinite(h[i]) else f"{h[i]:.0f}"
        toks.append(f"{st[i]}:{x[i]}:{hs}:{SHORT[a[i]]}{'*' if rnd[i] else ''}{edge}")
        still = still + 1 if k > 0 and x[i] == x[m[k - 1]] else 0
        if still > 12 and k < k1 - 6:
            # skip a long standstill, keep the last 6
            toks.append("...")
            nxt = k1 - 5
            for kk in range(nxt, k1 + 1):
                i = m[kk]
                pa = HAS_A[a[m[kk - 1]]]
                edge = "^" if (HAS_A[a[i]] and not pa) else ("v" if (pa and not HAS_A[a[i]]) else "")
                hs = "?" if not np.isfinite(h[i]) else f"{h[i]:.0f}"
                toks.append(f"{st[i]}:{x[i]}:{hs}:{SHORT[a[i]]}{'*' if rnd[i] else ''}{edge}")
            break
    res = "PASS" if len(after) else f"end x{x[m].max()}"
    print(f"ep {e:2d} [{res}]")
    for j in range(0, len(toks), 8):
        print("    " + "  ".join(toks[j:j + 8]))
