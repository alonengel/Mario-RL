"""Per unit: how often is it on while rising, after the rise, and while standing? (baseline, awake states)"""
import sys

import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = sys.argv[1] if len(sys.argv) > 1 else 0
res, t = load(call)
w = dict(np.load("base.npz"))
W8 = w["8.weight"]
L = labels(t)
h, ep = t["hidden"], t["episode"]
non = (h > 0.05).sum(1)
n = len(h)
drow, below = L["drow"], L["below"]
since = np.full(n, -1)
k = -1
for i in range(n):
    if i > 0 and ep[i] != ep[i - 1]:
        k = -1
    if drow[i] < 0:
        k = 0
    elif k >= 0:
        k += 1
        if below[i] and drow[i] == 0:
            k = -1
    since[i] = k
alive = (non >= 20) & L["ok"]
rise = alive & (drow < 0)
after1 = alive & (since >= 1) & (since <= 2)
after3 = alive & (since >= 3)
fall = alive & (drow > 0) & ~below
stand = alive & (since == -1) & below
print("n: rise", rise.sum(), "after 1-2", after1.sum(), "after 3+", after3.sum(), "falling in air", fall.sum(), "standing", stand.sum())
th = 0.5
score = (h[rise] > th).mean(0) - np.maximum((h[stand] > th).mean(0), (h[fall] > th).mean(0))
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
dA = W8[A].mean(0) - W8[N].mean(0)
print("unit  on:rise  after1-2 after3+  fall  stand | mean act rise / fall / stand | dA")
for u in np.argsort(-score)[:36]:
    print(f"{u:4d}   {np.mean(h[rise, u] > th):.2f}     {np.mean(h[after1, u] > th):.2f}     {np.mean(h[after3, u] > th):.2f}   {np.mean(h[fall, u] > th):.2f}  {np.mean(h[stand, u] > th):.2f}  |"
          f" {h[rise, u].mean():6.2f} {h[fall, u].mean():6.2f} {h[stand, u].mean():6.2f} | {dA[u]:+.2f}")
