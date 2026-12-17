"""Immediate decision changes of a global A-penalty (bias only). python try_global_a.py DELTA"""
import sys

import numpy as np

from common import NAMES, load_trace
from edit_tools import base, effect

d = float(sys.argv[1])
w = base()
for a in (2, 4, 5, 7, 9):
    w["9.bias"][a] -= np.float32(d)
out, rows, a_old, a_new = effect(w, 0, show=40)
t, _ = load_trace(0)
# how the changes are distributed over A-hold index (consecutive A decisions before, incl. this one)
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
ep, act = t["episode"], t["action"]
hold = np.zeros(len(ep), int)
for i in range(len(ep)):
    if HAS_A[act[i]]:
        hold[i] = 1 + (hold[i - 1] if i > 0 and ep[i - 1] == ep[i] else 0)
qmax = t["q"][rows].max(1)
ch = a_old != a_new
for lo, hi in [(1, 1), (2, 3), (4, 6), (7, 9), (10, 14), (15, 10 ** 6)]:
    s = (hold[rows] >= lo) & (hold[rows] <= hi) & (qmax > 20)
    print(f"Qmax>20, A-hold {lo}-{hi}: changed {int(ch[s].sum())}/{int(s.sum())}")
