"""Which jump starts are decided by a small margin? Standing decisions where A was pressed and Mario then rose
(a real jump start), grouped by place: margin of the best A-action over the best other action.
python work/fragile.py CALL"""
import sys

import numpy as np

from conv import head
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 5
w = dict(np.load(f"log/calls/{call:03d}/weights.npz"))
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
q, h = head(w, f)
mA = q[:, A].max(1) - q[:, N].max(1)
x = t["x_before"]
n = len(x)
start = np.zeros(n, bool)
start[:-1] = stand[:-1] & (rk[1:] == 0) & (t["episode"][1:] == t["episode"][:-1]) & ~t["random"][:-1]
bins = [(150, 330, "first Goomba"), (380, 470, "pipe 1"), (520, 600, "pipe 2"), (640, 740, "pipe 3 / Goomba"), (780, 910, "pipe 4"), (930, 1000, "top of pipe 4"),
        (1040, 1110, "pit 1"), (1150, 1330, "blocks"), (1330, 1380, "pit 2"), (1430, 1700, "Goombas / Koopa"), (1700, 1900, "Goombas under blocks"),
        (1900, 2110, "Goombas 2"), (2110, 2200, "stairs 1"), (2200, 2235, "valley"), (2236, 2320, "stairs 1 down"), (2320, 2405, "stairs 2"), (2405, 2450, "top of stairs 2"),
        (2480, 2800, "after pit 3"), (2800, 2880, "last pipe"), (2880, 3050, "last stairs")]
print("place | jump starts | margin percentiles [5, 25, 50] | share below +1 | share below +2")
for lo, hi, name in bins:
    m = valid & start & (x >= lo) & (x < hi)
    if m.sum() < 3:
        continue
    v = mA[m]
    print(f"{name:22s} n={m.sum():3d}  {np.percentile(v, [5, 25, 50])}   {np.mean(v < 1):.2f}   {np.mean(v < 2):.2f}")
