"""For every decision of the unique pit approaches (ahead -48..+60), the s2 network's Q gap of R+A, R+A+B and R+B to the
best action (recomputed from cached features with the current network), with phase and A state.
python gaps.py PIT"""
import sys
from pathlib import Path

import numpy as np

from common import HAS_A, SHORT, feats, net, qh, trace

HERE = Path(__file__).resolve().parent
PIT = int(sys.argv[1])
edge = 1104 if PIT == 1 else 1376
APP = {1: [(0, 2), (0, 9), (0, 12), (0, 17), (0, 26), (1, 2), (1, 3), (1, 10), (1, 18), (1, 20), (1, 22), (1, 26), (1, 28),
           (2, 2), (2, 7), (2, 8), (2, 11), (2, 20), (2, 26)],
       2: [(0, 2), (0, 17), (1, 2), (1, 10), (1, 20), (1, 22), (1, 26), (1, 28), (2, 2), (2, 7), (2, 11), (2, 20), (2, 26)]}
w = net("s2")
Q = {}
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    Q[c] = qh(w, f)[0]
T = {c: trace(c) for c in (0, 1, 2)}
TR = {c: np.load(HERE / f"track_{c}.npz") for c in (0, 1, 2)}
for c, e in APP[PIT]:
    t, tr = T[c], TR[c]
    m = np.flatnonzero(t["episode"] == e)
    out = []
    for i in m:
        a = edge - t["x_before"][i]
        if not (-48 <= a <= 60):
            continue
        q = Q[c][i]
        b = tr["bottom"][i]
        ph = "G" if 71 <= b <= 73 else ("P" if b >= 74 else ("u" if b < tr["bottom"][i - 1] else ("d" if b > tr["bottom"][i - 1] else "^")) if np.isfinite(b) else "?")
        held = "H" if HAS_A[t["action"][i - 1]] else "f"
        g = SHORT[int(q.argmax())]
        out.append(f"{a:+4d}{ph}{held} {g}:{q[2] - q.max():+.1f}/{q[4] - q.max():+.1f}/{q[3] - q.max():+.1f}")
    print(f"c{c}e{e:02d}: " + " | ".join(out))
print("format: ahead phase Aheld(H)/free(f) greedy(s2): Ra gap / Rab gap / Rb gap (to max Q)")
