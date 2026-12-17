"""List all greedy changes (edited vs current net) on unique exact states of traces 000-002, with x, height,
transition, margins and the edited unit's activation. Usage: changes.py EDIT.npz unit [xmin xmax]"""
import hashlib
import sys

import numpy as np

from common import CUR, ME, SHORT, load_call, load_w, qh

wn = load_w(ME / sys.argv[1])
unit = int(sys.argv[2])
xmin = int(sys.argv[3]) if len(sys.argv) > 3 else 0
xmax = int(sys.argv[4]) if len(sys.argv) > 4 else 99999
wc = load_w(CUR)
seen = set()
rows = []
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    q0, _, _ = qh(wc, d["feat"])
    q1, h1, _ = qh(wn, d["feat"])
    a0, a1 = q0.argmax(1), q1.argmax(1)
    for i in np.flatnonzero(d["exact"] & (a0 != a1)):
        key = hashlib.md5(d["picture"][d["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        x = d["x_before"][i]
        if not (xmin <= x <= xmax):
            continue
        s = np.sort(q0[i])[::-1]
        rows.append((x, c, d["episode"][i], d["step"][i], T["height"][i], SHORT[a0[i]], SHORT[a1[i]], s[0] - s[1],
                     h1[i, unit], q0[i].max()))
rows.sort()
for r in rows:
    print(f"x {r[0]:4d} c{r[1]} e{r[2]:2d} st{r[3]:4d} h{r[4]:4.0f} {r[5]:4s}->{r[6]:4s} ref-gap {r[7]:5.2f} "
          f"unit {r[8]:5.2f} maxQ {r[9]:6.1f}")
print("total", len(rows))
