"""Which hidden units make Q1-Q0 in chosen decisions. usage: a6_contrib.py CALL EP STEP0 STEP1"""
import sys

import numpy as np

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call, epi, s0, s1 = (int(v) for v in sys.argv[1:5])
w = dict(np.load("base.npz"))
d = w["9.weight"][1] - w["9.weight"][0]
db = w["9.bias"][1] - w["9.bias"][0]
t = np.load(f"log/calls/{call:03d}/trace.npz")
m = np.flatnonzero((t["episode"] == epi) & (t["step"] >= s0) & (t["step"] < s1))
H = t["hidden"][m].astype(np.float32)
C = H * d
print("bias diff %.3f" % db)
for i, r in enumerate(m):
    dq = t["q"][r, 1] - t["q"][r, 0]
    o = np.argsort(-np.abs(C[i]))[:10]
    print(f"s{t['step'][r]} x{t['x_before'][r]} {'J' if t['action'][r] else '.'}{'r' if t['random'][r] else ' '} dq {dq:+6.2f} | " +
          " ".join(f"{h}:{C[i, h]:+.2f}" for h in o))
