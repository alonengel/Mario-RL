"""Print, for each episode that reaches it, the decisions in a window of x.
usage: a5_window.py CALL X0 X1"""
import json
import sys

import numpy as np

call, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
folder = f"log/calls/{call:03d}"
res = json.load(open(f"{folder}/result.json"))
t = np.load(f"{folder}/trace.npz")
ep, st, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
for r in res["episodes"]:
    m = np.flatnonzero((ep == r["episode"]) & (x >= x0) & (x <= x1))
    if not len(m):
        continue
    print(f"\nep {r['episode']:2d} max_x {r['max_x']:4d} {r['end']}  steps {st[m[0]]}..{st[m[-1]]}")
    for lo in range(0, len(m), 40):
        mm = m[lo:lo + 40]
        print("   x   :", " ".join(f"{v:4d}" for v in x[mm]))
        print("   act :", " ".join(f"{('J' if a else '.') + ('r' if r_ else ''):>4s}" for a, r_ in zip(act[mm], rnd[mm])))
        print("   dq  :", " ".join(f"{v:4.1f}" for v in (q[mm, 1] - q[mm, 0])))
