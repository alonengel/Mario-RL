"""Decision-by-decision view of selected episode stretches: phase, feet, action, Q gaps, key units.
usage: python s3_sequences.py EP FROM TO [EP FROM TO ...]"""
import sys
import numpy as np
from syn_common import load, NAMES, PH

d = load()
rows, h, q = d["rows"], d["h"], d["q"]
ri = {r: i for i, r in enumerate(rows)}
W9 = d["w"]["9.weight"].astype(np.float64)
m = W9.mean(0)
U = [463, 335, 349, 367, 322, 432, 137, 244, 122, 15, 89, 227, 446, 148]
args = list(map(int, sys.argv[1:]))
for k in range(0, len(args), 3):
    e, a, b = args[k:k + 3]
    print(f"--- ep {e} pos {a}-{b}")
    print(" pos    x ph feet act      rnd  Qmax  RAB-RB RAB-max  RB-max   v    " + " ".join(f"{u:>5d}" for u in U))
    for r in np.flatnonzero(d["ep"] == e):
        p = d["pos"][r] - (d["pos"][np.flatnonzero(d["ep"] == e)[0]])
        if p < a or p > b:
            continue
        if r not in ri:
            continue
        i = ri[r]
        qq = q[i]
        print(f"{p:4d} {d['x'][r]:5d} {PH[int(d['phase'][r])]:>2s} {d['feet'][r]:4d} {NAMES[d['act'][r]]:7s} {'*' if d['rnd'][r] else ' '} "
              f"{qq.max():6.1f} {qq[4]-qq[3]:7.2f} {qq[4]-qq.max():7.2f} {qq[3]-qq.max():7.2f} {h[i] @ m:6.1f}  "
              + " ".join(f"{h[i, u]:5.1f}" for u in U))
