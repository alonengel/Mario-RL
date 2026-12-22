"""The top of the second staircase (x 2395-2450): what the network sees and wants, decision by decision."""
import sys

import numpy as np

from lib import ACT, load
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
rows_all = []
for call in (0, 2):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    h, x, q = t["hidden"], t["x_before"], t["q"]
    row = L["row"]
    sel = np.flatnonzero(valid & (x >= 2395) & (x <= 2452) & (row >= 5) & (row <= 6))
    for j in sel:
        mA = q[j][A].max() - q[j][N].max()
        nxt_row = L["row"][j + 1] if j + 1 < len(x) and t["episode"][j + 1] == t["episode"][j] else -1
        rows_all.append((call, t["episode"][j], x[j], row[j], L["drow"][j], bool(L["below"][j]), ACT[t["action"][j]] + ("*" if t["random"][j] else ""), mA, nxt_row, j))
print("call ep    x row drow solid_below action  A-margin  next_row")
for r in rows_all:
    print(f"{r[0]:3d} {r[1]:3d} {r[2]:5d} {r[3]:3d} {r[4]:+3d}   {str(r[5]):5s}     {r[6]:8s} {r[7]:+7.2f}   {r[8]:3d}")
