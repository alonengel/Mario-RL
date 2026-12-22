"""Second staircase: the rising decisions in rows 6 and 5 (x 2365-2425). Who holds A there?
python work/stairs2row6.py CALL"""
import json
import sys

import numpy as np

from conv import head
from lib import ACT
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 6
w = dict(np.load(f"log/calls/{call:03d}/weights.npz"))
base = dict(np.load("base.npz"))
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
q, h = head(w, f)
x = t["x_before"]
end = {r["episode"]: r["max_x"] for r in json.load(open(f"log/calls/{call:03d}/result.json"))["episodes"]}
units = [277, 503, 402, 318, 113, 46, 118, 337, 141, 469, 289, 254]
W8 = w["8.weight"]
dW = W8 - base["8.weight"]
print("ep  max_x     x row rise#  action   A-margin | " + " ".join(f"u{u:<4d}" for u in units) + " | boost from my edits (A-actions)")
for j in np.flatnonzero(valid & (x >= 2365) & (x <= 2425) & (L["row"] <= 6) & (L["row"] >= 5) & (L["drow"] < 0)):
    mA = q[j][A].max() - q[j][N].max()
    edit = (h[j] * dW[4]).sum()
    print(f"{t['episode'][j]:2d}  {end[t['episode'][j]]:5d}  {x[j]:5d}  {L['row'][j]}   {rk[j]:2d}   {ACT[t['action'][j]]:6s}{'*' if t['random'][j] else ' '} {mA:+7.2f} | " + " ".join(f"{h[j, u]:5.1f}" for u in units) + f" | {edit:+.1f}")
