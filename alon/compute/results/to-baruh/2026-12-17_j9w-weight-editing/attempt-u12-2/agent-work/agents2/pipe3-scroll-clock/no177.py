"""What would the current net choose at the pipe faces without unit 177's push? Per group (unique states), count the
argmax of Q - 2.5*h177*e_RAB, and the margin of the best non-A action over the best A action."""
import hashlib
from collections import Counter

import numpy as np

from common import ME, SHORT, HAS_A, load_call

stats = {}
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    fc = np.load(ME.parents[1] / "cache" / f"feat{c:03d}.npz")
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pr = g["face"], g["k"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    q = T["qc"].copy()
    q[:, 4] -= 2.5 * T["hc"][:, 177]
    for i in np.flatnonzero(fc["exact"]):
        p = face[i]
        if p not in (2, 3, 4):
            continue
        if k[i] <= 2:
            n = f"T{k[i]}"
        elif scr[i] == 0 and h[i] < 6:
            n = "S"
        elif scr[i] == 0 and h[i] >= 8:
            n = "RF"
        else:
            continue
        key = hashlib.md5(d["picture"][fc["idx"][i]].tobytes()).hexdigest()
        st = stats.setdefault((p, n), {"seen": set(), "arg": Counter(), "marg": []})
        if key in st["seen"]:
            continue
        st["seen"].add(key)
        st["arg"][SHORT[q[i].argmax()]] += 1
        st["marg"].append(q[i][~HAS_A].max() - q[i][HAS_A].max())
for (p, n) in sorted(stats):
    st = stats[(p, n)]
    m = np.array(st["marg"])
    print(f"pipe {p} {n:3s} n={len(m):4d} argmax without 177: {dict(st['arg'].most_common(5))}  "
          f"nonA-minus-A margin p10 {np.percentile(m, 10):5.2f} med {np.median(m):5.2f} p90 {np.percentile(m, 90):5.2f}")
