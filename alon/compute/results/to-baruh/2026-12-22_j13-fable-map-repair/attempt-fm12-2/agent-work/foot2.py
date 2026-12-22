"""The decision just before landing in front of the second staircase (x 2300-2322, row 9): who presses A?"""
import numpy as np

from conv import head
from lib import ACT
from make5 import build as build5
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w5 = build5()
W8 = w5["8.weight"]
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
rows = []
for call in (4, 5):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    q, h = head(w5, f)
    x = t["x_before"]
    sel = np.flatnonzero(valid & (x >= 2300) & (x <= 2324) & (L["row"] == 9) & ~L["below"])
    for j in sel:
        nxt = L["row"][j + 1] if j + 1 < len(x) else -1
        rows.append((call, t["episode"][j], x[j], nxt, q[j][A].max() - q[j][N].max(), ACT[q[j].argmax()], h[j]))
print("call ep    x  next_row  A-margin  action | units 337 162 181 250 475 | strongest pushes for A (unit: act * dA)")
dA = W8[A].mean(0) - W8[N].mean(0)
for r in rows:
    h = r[6]
    con = h * dA
    top = np.argsort(-con)[:5]
    neg = np.argsort(con)[:3]
    print(f"{r[0]:3d} {r[1]:3d} {r[2]:5d}   {r[3]:3d}    {r[4]:+6.2f}   {r[5]:6s} | {h[337]:4.1f} {h[162]:4.1f} {h[181]:4.1f} {h[250]:4.1f} {h[475]:4.1f} | "
          + " ".join(f"{u}:{con[u]:+.1f}" for u in top) + "  //  " + " ".join(f"{u}:{con[u]:+.1f}" for u in neg))
