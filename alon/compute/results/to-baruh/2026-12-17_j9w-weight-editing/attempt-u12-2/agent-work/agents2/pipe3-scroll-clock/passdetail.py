"""For an edited net vs the current net: every run-up pass (pipes 2-4, unique) decision by decision:
x/height/current action>edited action, marking changes.  Usage: passdetail.py EDIT.npz [only_changed=1]"""
import hashlib
import sys

import numpy as np

from common import CUR, ME, SHORT, load_call, load_w, qh

wn = load_w(ME / sys.argv[1])
only = (sys.argv[2] != "0") if len(sys.argv) > 2 else True
wc = load_w(CUR)
seen = set()
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    pr = g["passrise"]
    q0, _, _ = qh(wc, d["feat"])
    q1, _, _ = qh(wn, d["feat"])
    a0, a1 = q0.argmax(1), q1.argmax(1)
    ep, st, x, act, rnd = d["episode"], d["step"], d["x_before"], d["action"], d["random"]
    for e in np.unique(ep):
        rows = np.flatnonzero((ep == e) & (pr > 0))
        for p in np.unique(pr[rows]) if len(rows) else []:
            rr = rows[pr[rows] == p]
            key = hashlib.md5(b"".join(d["picture"][i].tobytes() for i in rr)).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            ch = [i for i in rr if a0[i] != a1[i]]
            if only and not ch:
                continue
            line = " ".join(f"{x[i]}/h{T['height'][i]:.0f}/{SHORT[a0[i]]}{'>' + SHORT[a1[i]] if a0[i] != a1[i] else ''}"
                            f"{'(rec ' + SHORT[act[i]] + ('*' if rnd[i] else '') + ')' if act[i] != a0[i] else ''}"
                            for i in rr)
            print(f"c{c} e{e:2d} pipe {p}: {line}")
