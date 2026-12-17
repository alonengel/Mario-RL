"""Sequence with Mario top row (action-prior tracker; ground ~66) and Q margins:
python seqtrack.py EP FROM TO"""
import sys

import numpy as np

from common import load, SHORT, ROOT

d = load()
ep, step, x, q, act, rnd, dx = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"], d["dx"]
tr = np.load(ROOT / "work/agents/action-prior/mario_track.npz")
top, cam = tr["top"], tr["cam"]
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
print("step    x  dx  scrx top  act    maxQ | Rab-Rb  Rab-best  best")
for i in m:
    o = np.argsort(-q[i])
    print(f"{step[i]:4d} {x[i]:5d} {dx[i]:3d} {x[i]-cam[i]:5.0f} {top[i]:3d} {SHORT[act[i]]:>4s}{'*' if rnd[i] else ' '} {q[i].max():6.1f} | "
          f"{q[i][4]-q[i][3]:6.2f} {q[i][4]-q[i][o[0]] if o[0]!=4 else q[i][4]-q[i][o[1]]:7.2f}  {SHORT[o[0]]}")
