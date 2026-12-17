"""Which units drive a left choice? For a set of rows (given as CALL:EP:STEP), split Q[left action] - Q[best non-left]
(step-2 network) into per-unit contributions h_u * (W9[left,u] - W9[repl,u]) and print the mean over the set of the
top units, side by side for two sets (A and B).
Usage: python work/analysis/lateleft/ll17_decomp.py A_ITEMS B_ITEMS   (items comma-separated CALL:EP:STEP)"""
import sys
import numpy as np
from lllib import load, LEFT, NONLEFT, try2

w = try2()
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
cache = {}


def contribs(items):
    out = []
    for s in items.split(","):
        call, ep, step = (int(v) for v in s.split(":"))
        if call not in cache:
            cache[call] = load(call)
        d = cache[call]
        tr = d["tr"]
        i = np.flatnonzero((tr["episode"] == ep) & (tr["step"] == step))[0]
        p = d["pos"][i]
        h = np.maximum(d["pre"][p].astype(np.float64), 0)
        q = W9 @ h + b9
        la = LEFT[int(np.argmax(q[LEFT]))]
        ra = NONLEFT[int(np.argmax(q[NONLEFT]))]
        c = h * (W9[la] - W9[ra])
        out.append((c, q[la] - q[ra], b9[la] - b9[ra]))
    C = np.array([o[0] for o in out])
    return C, np.array([o[1] for o in out]), np.array([o[2] for o in out])


CA, LA_, BA = contribs(sys.argv[1])
CB, LB_, BB = contribs(sys.argv[2])
print(f"set A: n {len(CA)}, mean lead {LA_.mean():.2f} (bias part {BA.mean():.2f}); set B: n {len(CB)}, mean lead {LB_.mean():.2f}")
mA, mB = CA.mean(0), CB.mean(0)
order = np.argsort(-(np.abs(mA) + np.abs(mB)))
print(f"{'unit':>4s} {'A mean':>7s} {'B mean':>7s}   (contribution to left - best non-left)")
for u in order[:25]:
    print(f"{u:4d} {mA[u]:7.2f} {mB[u]:7.2f}")
