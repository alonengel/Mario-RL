"""Print recorded maps of a scoring call:  look.py CALL EPISODE [a:b]"""
import sys

import numpy as np

call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"], t["q"]
CH = np.array(list(".#EM"))


def show(i):
    print(f"--- row {i} ep {ep[i]} step {step[i]} x {x[i]} act {act[i]} rnd {int(rnd[i])} dq {q[i][1] - q[i][0]:+.2f}")
    for r in range(13):
        print(f"{r:2d} " + "".join(CH[pic[i][r]]))


if len(sys.argv) <= 2:
    print({k: t[k].shape for k in t.files})
    sys.exit()
e = int(sys.argv[2])
idx = np.flatnonzero(ep == e)
print("episode", e, "rows", len(idx), "steps", step[idx[0]], "..", step[idx[-1]])
sel = sys.argv[3] if len(sys.argv) > 3 else "all"
if sel == "all":
    for i in idx:
        show(i)
else:
    a, b = sel.split(":")
    a = int(a) if a else None
    b = int(b) if b else None
    for i in idx[a:b]:
        show(i)
