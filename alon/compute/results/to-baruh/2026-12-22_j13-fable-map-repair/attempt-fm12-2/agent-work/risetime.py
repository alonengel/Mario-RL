"""Time course of the 'rising' units through a jump, and how long A is held after take-off (baseline trace)."""
import sys

import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
L = labels(t)
h, q, a, ep = t["hidden"], t["q"], t["action"], t["episode"]
non = (h > 0.05).sum(1)
n = len(h)
drow, below = L["drow"], L["below"]
isA = np.isin(a, [2, 4, 5, 7, 9])
groups = {
    "A: 318 277 469 289 402 263 503 189 254": [318, 277, 469, 289, 402, 263, 503, 189, 254],
    "B: 503 277 469": [503, 277, 469],
    "C: A + 158 95 232 286": [318, 277, 469, 289, 402, 263, 503, 189, 254, 158, 95, 232, 286],
}
# decisions since the last upward row change (0 = Mario rose in the last decision), within air time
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
            k = -1  # standing again
    since[i] = k
# decisions since take-off (first rising decision after standing)
rise_idx = np.full(n, -1)
k = -1
for i in range(n):
    if i > 0 and ep[i] != ep[i - 1]:
        k = -1
    if drow[i] < 0:
        k = k + 1 if k >= 0 else 0
    else:
        k = -1 if (below[i] or drow[i] > 0) else (k if k < 0 else k)  # same row in the air: keep counting only while rising
        if not below[i] and drow[i] == 0 and k >= 0:
            pass
    rise_idx[i] = k if drow[i] < 0 else -1
alive = non >= 40
for name, g in groups.items():
    s = h[:, g].sum(1)
    print(name)
    for d in range(0, 7):
        m = (since == d) & alive
        if m.sum() < 20:
            continue
        lab = "rose in the last decision" if d == 0 else f"{d} decisions after the last rise"
        print(f"   {lab:32s} n={m.sum():5d} sum pct[10,25,50,75] {np.percentile(s[m], [10, 25, 50, 75])} frac>2 {np.mean(s[m] > 2):.2f} frac>5 {np.mean(s[m] > 5):.2f}  still in air {np.mean(~below[m]):.2f}")
    m = (since == -1) & alive & below
    print(f"   {'standing':32s} n={m.sum():5d} sum pct[10,25,50,75,90,95] {np.percentile(s[m], [10, 25, 50, 75, 90, 95])} frac>2 {np.mean(s[m] > 2):.2f} frac>5 {np.mean(s[m] > 5):.2f}")
    for d in range(0, 8):
        m = (rise_idx == d) & alive
        if m.sum() < 20:
            continue
        print(f"   rising decision #{d}: n={m.sum():4d} frac>2 {np.mean(s[m] > 2):.2f} frac>5 {np.mean(s[m] > 5):.2f}  median {np.median(s[m]):.1f}  A chosen now {np.mean(isA[m]):.2f}  rows {np.bincount(L['row'][m], minlength=11)[:11]}")
