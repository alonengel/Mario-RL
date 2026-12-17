"""Where outside the pit zones is unit 37's pre-activation (s2) above a threshold? python z37_else.py T"""
import sys
from collections import Counter

import numpy as np

from common import SHORT, feats, net, qh, trace

T = float(sys.argv[1])
w = net("s2")
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    q, h, z = qh(w, f)
    t = trace(c)
    x = t["x_before"]
    pitzone = ((x >= 950) & (x <= 1150)) | ((x >= 1250) & (x <= 1430))
    m = (z[:, 37] > T) & ~pitzone
    print(f"call {c}: states with z37 > {T}: {(z[:, 37] > T).sum()} total, {m.sum()} outside pit zones")
    xs = x[m]
    hist = Counter((int(v) // 50) * 50 for v in xs)
    print("   by x bin:", sorted(hist.items()))
    g = q.argmax(1)
    print("   greedy actions there:", Counter(SHORT[a] for a in g[m]).most_common())
    ra_gap = q[m, 2] - q[m].max(1)
    print("   Ra gap there: p10 %.2f p50 %.2f p90 %.2f" % tuple(np.percentile(ra_gap, [10, 50, 90])) if m.sum() else "")
    print("   z37-T there: p50 %.2f p90 %.2f max %.2f" % tuple(np.percentile(z[m, 37] - T, [50, 90, 100])) if m.sum() else "")
