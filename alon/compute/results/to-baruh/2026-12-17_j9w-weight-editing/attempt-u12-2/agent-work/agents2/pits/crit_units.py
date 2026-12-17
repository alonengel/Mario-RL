"""Pre-activations of selected units (s2) and Q gaps at the critical pit decisions."""
import numpy as np

from common import SHORT, feats, net, qh, trace

w = net("s2")
U = [37, 447, 230, 343, 129, 463, 89, 15]
CRIT = [("want", 1, 18, 175), ("want", 2, 8, 139), ("want", 2, 8, 140), ("want", 1, 10, 200), ("want", 1, 22, 204),
        ("want", 1, 22, 202), ("want", 1, 22, 201), ("NOT", 0, 17, 344), ("NOT", 0, 17, 343), ("NOT", 1, 10, 199),
        ("dies", 2, 11, 401), ("ok", 0, 17, 345), ("p2air", 0, 17, 368), ("p2air", 0, 17, 369), ("p2air", 1, 2, 193),
        ("p2air", 1, 26, 217), ("p2air", 2, 20, 193)]
cache = {}
print("tag   state        x   act |" + "".join(f" z{u:<5d}" for u in U) + " | Ra gap Rab gap")
for tag, c, e, s in CRIT:
    if c not in cache:
        f, ex, _ = feats(c)
        cache[c] = (qh(w, f), trace(c))
    (q, h, z), t = cache[c]
    i = np.flatnonzero((t["episode"] == e) & (t["step"] == s))[0]
    print(f"{tag:5s} c{c}e{e:02d}s{s:3d} {t['x_before'][i]:5d} {SHORT[t['action'][i]]:3s} |" + "".join(f" {z[i, u]:6.1f}" for u in U)
          + f" | {q[i, 2] - q[i].max():6.2f} {q[i, 4] - q[i].max():6.2f}")
