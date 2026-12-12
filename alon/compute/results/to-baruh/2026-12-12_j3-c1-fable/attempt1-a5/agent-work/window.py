"""Print decisions of every episode inside an x window: python work/window.py CALL X0 X1"""
import json, sys
import numpy as np

call, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
res = json.load(open(f"log/calls/{call}/result.json"))
t = np.load(f"log/calls/{call}/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
d = q[:, 1] - q[:, 0]
for r in res["episodes"]:
    m = (ep == r["episode"]) & (xb >= x0) & (xb <= x1)
    if not m.any():
        continue
    idx = np.flatnonzero(m)
    print(f"ep {r['episode']:2d} max_x {r['max_x']:4d} {r['end']}  (first row idx {idx[0]})")
    for s in range(0, len(idx), 30):
        j = idx[s:s + 30]
        print("    x   :", " ".join(f"{v:4d}" for v in xb[j]))
        print("    act :", " ".join(f"{'R' if r_ else ' '}{a:3d}" for a, r_ in zip(act[j], rnd[j])))
        print("    dq  :", " ".join(f"{v:4.1f}"[:4] for v in d[j]))
