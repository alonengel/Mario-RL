"""Step-3 decisions at the pit-1 rows that matter, and the R+B push each needs to flip (qmax - Q[R+B]).

For every approach (approaches.json): the hop take-off rows (d > 101, network or random), the long-jump take-off row,
and the F2 ground rows; step-3 greedy, step-3 a_pref, recorded action, needed R+B push.
Also prints, per approach, the step-3 a_pref along the ground rows between the pipe-4 landing and x 1100.
Usage: python p12_needed.py -> needed.txt
"""
import json

import numpy as np

from p1lib import HERE, load, cache, SHORT, apref

recs = json.loads((HERE / "approaches.json").read_text())
zz = np.load(HERE / "zones.npz")
lines = []
cur = None
for rec in recs:
    call, e = rec["call"], rec["ep"]
    if call != cur:
        res, tr, z = load(call)
        c = cache(call)
        pos = {r: i for i, r in enumerate(c["rows"])}
        zone = zz[f"zone_{call}"]
        cur = call
    m = np.flatnonzero(tr["episode"] == e)
    parts = []
    for i in m:
        x = tr["x_before"][i]
        if x < 944 or x > 1104 or i not in pos:
            continue
        if zone[i] not in (2, 3, 4, 5, 8):
            continue
        q = c["q"][pos[i]]
        need = q.max() - q[3]
        tag = {2: "L", 3: "HOP", 4: "R", 5: "LJ", 8: "F2"}[zone[i]]
        parts.append(f"{x}:{tag}:{SHORT[int(q.argmax())]}{apref(q):+.2f}(n{need:.2f})" + ("*" if tr["random"][i] else ""))
    lines.append(f"c{call} e{e:2d} {rec['outcome']:9s} landing {rec['L0_x']} dx {rec['L0_dx']}: " + " ".join(parts))
(HERE / "needed.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
