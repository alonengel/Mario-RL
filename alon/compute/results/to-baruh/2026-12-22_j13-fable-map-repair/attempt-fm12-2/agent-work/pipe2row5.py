"""Over pipe 2: the decision in which Mario has just risen into row 5 (x 595-630). Held or not, and why?
python work/pipe2row5.py CALL"""
import sys

import numpy as np

from conv import head
from lib import ACT
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 5
w = dict(np.load(f"log/calls/{call:03d}/weights.npz"))
base = dict(np.load("base.npz"))
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
q, h = head(w, f)
qb, _ = head(base, f)
x = t["x_before"]
res_end = {}
import json
for r in json.load(open(f"log/calls/{call:03d}/result.json"))["episodes"]:
    res_end[r["episode"]] = r["max_x"]
sel = np.flatnonzero(valid & (x >= 595) & (x <= 632) & (L["row"] == 5) & (L["drow"] < 0))
units = [277, 503, 402, 318, 113, 46, 118, 141, 469, 254, 289]
print("ep  max_x    x rise#  action  A-margin (base net) | " + " ".join(f"u{u:<4d}" for u in units))
for j in sel:
    mA = q[j][A].max() - q[j][N].max()
    mB = qb[j][A].max() - qb[j][N].max()
    print(f"{t['episode'][j]:2d}  {res_end[t['episode'][j]]:5d} {x[j]:5d}  {rk[j]:2d}   {ACT[t['action'][j]]:6s}{'*' if t['random'][j] else ' '} {mA:+6.2f} ({mB:+6.2f})     | " + " ".join(f"{h[j, u]:5.1f}" for u in units))
