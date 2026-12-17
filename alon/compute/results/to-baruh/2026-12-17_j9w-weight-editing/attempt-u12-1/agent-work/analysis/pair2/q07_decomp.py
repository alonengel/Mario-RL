"""Decomposition of a Q difference into unit contributions (try4), for chosen rows against reference rows.
contribution of unit u to Q[a] - Q[b] = h_u * (W9[a,u] - W9[b,u]); bias part separate.
Usage: python work/analysis/pair2/q07_decomp.py A B CALL:EP:STEP[,CALL:EP:STEP...] [REFCALL:EP:STEP,...] [--top N]
  A, B = action ids. The first group is the target set, the optional second group the reference set; prints the
  mean difference per set and the units with the largest mean change (target minus reference)."""
import sys

import numpy as np

from q00_lib import load, try4, SH

args = sys.argv[1:]
top = 15
if "--top" in args:
    k = args.index("--top")
    top = int(args[k + 1])
    args = args[:k] + args[k + 2:]
a, b = int(args[0]), int(args[1])
w = try4()
W9 = w["9.weight"].astype(np.float64)
dw = W9[a] - W9[b]
db = float(w["9.bias"][a] - w["9.bias"][b])
cache = {}


def rows(spec):
    out = []
    for s in spec.split(","):
        call, ep, st = (int(v) for v in s.split(":"))
        if call not in cache:
            cache[call] = load(call, with_state=False)
        d = cache[call]
        k = np.flatnonzero((d["episode"] == ep) & (d["step"] == st))[0]
        h = np.maximum(d["pre4"][k].astype(np.float64), 0)
        out.append((s, h))
    return out


T = rows(args[2])
R = rows(args[3]) if len(args) > 3 else []
print(f"Q[{SH[a]}] - Q[{SH[b]}]: bias part {db:+.2f}")
for s, h in T + R:
    print(f"  {s}: {h @ dw + db:+.2f}")
ct = np.mean([h * dw for s, h in T], 0)
if R:
    cr = np.mean([h * dw for s, h in R], 0)
    diff = ct - cr
    print(f"target mean {ct.sum() + db:+.2f}, reference mean {cr.sum() + db:+.2f}; largest changes (target - reference):")
    for u in np.argsort(-np.abs(diff))[:top]:
        ht = np.mean([h[u] for s, h in T])
        hr = np.mean([h[u] for s, h in R])
        print(f"  unit {u:3d}: {diff[u]:+6.2f}  (h target {ht:6.1f}, ref {hr:6.1f}, w diff {dw[u]:+.3f})")
else:
    print("largest contributions (target mean):")
    for u in np.argsort(-np.abs(ct))[:top]:
        print(f"  unit {u:3d}: {ct[u]:+6.2f}  (h {np.mean([h[u] for s, h in T]):6.1f}, w diff {dw[u]:+.3f})")
