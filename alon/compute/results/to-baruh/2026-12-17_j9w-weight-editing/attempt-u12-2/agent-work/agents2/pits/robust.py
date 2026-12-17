"""Robustness of the pit unit outside the pit zones: for every recorded state (calls 0-2) outside x 1000-1150 and
1300-1440, how much would the gate g = z37 - 4*(f781+f2692+f2693) have to rise for the edited network (weights a on R+A,
b on R+A+B) to change the greedy action?  delta = (13 - g) + min over {R+A, R+A+B} of (gap to max Q / weight).
python robust.py A B"""
import sys

import numpy as np

from common import feats, net, pre, qh, trace

a, b = float(sys.argv[1]), float(sys.argv[2])
w = net("s2")
D = []
for c in (0, 1, 2):
    f, ex, _ = feats(c)
    q, h, z = qh(w, f)
    g = z[:, 37] - 4 * (f[:, 781] + f[:, 2692] + f[:, 2693])
    t = trace(c)
    x = t["x_before"]
    out = ~(((x >= 1000) & (x <= 1150)) | ((x >= 1300) & (x <= 1440)))
    mx = q.max(1)
    need = np.minimum((mx - q[:, 2]) / a, (mx - q[:, 4]) / b)
    delta = np.maximum(13 - g, 0) + need
    already = (q[:, 2] >= mx) | (q[:, 4] >= mx)  # greedy already R+A or R+A+B: pushing cannot change it to something else
    m = out & ~already
    D.append((c, delta[m], x[m], t["episode"][m], t["step"][m], g[m], need[m]))
for c, d, x, e, s, g, need in D:
    o = np.argsort(d)[:6]
    print(f"call {c}: states {len(d)}; delta p1 {np.percentile(d, 1):.2f} min {d.min():.2f}")
    for k in o:
        print(f"    e{e[k]} s{s[k]} x {x[k]} gate {g[k]:.2f} push-needed/weight {need[k]:.2f} delta {d[k]:.2f}")
