"""Per episode of trace 002 (produced by the current net): first decision whose greedy action changes under the edit
(non-random rows only), with x, height and the change; and the episode's outcome.  Usage: firstdev.py EDIT.npz"""
import json
import sys

import numpy as np

from common import CUR, ME, ROOT, SHORT, load_call, load_w, qh

wn = load_w(ME / sys.argv[1])
wc = load_w(CUR)
d = load_call(2)
T = np.load(ME / "table_002.npz")
res = json.loads((ROOT / "log" / "calls" / "002" / "result.json").read_text())["episodes"]
q0, _, _ = qh(wc, d["feat"])
q1, _, _ = qh(wn, d["feat"])
a0, a1 = q0.argmax(1), q1.argmax(1)
ep, st, x, rnd = d["episode"], d["step"], d["x_before"], d["random"]
for e in range(30):
    m = np.flatnonzero((ep == e) & d["exact"] & ~rnd & (a0 != a1))
    out = res[e]
    if len(m) == 0:
        print(f"ep {e:2d} (max_x {out['max_x']:4d}): no change")
        continue
    i = m[0]
    print(f"ep {e:2d} (max_x {out['max_x']:4d}): first change step {st[i]} x {x[i]} h {T['height'][i]:.0f} "
          f"{SHORT[a0[i]]} -> {SHORT[a1[i]]} (changes in episode: {len(m)})")
