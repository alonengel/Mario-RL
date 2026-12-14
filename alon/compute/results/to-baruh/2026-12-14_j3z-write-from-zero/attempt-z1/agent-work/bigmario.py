"""Statistics over all recorded calls: how many Mario cells per map (2 = big Mario), which columns/rows he is in,
and how many enemies are visible.   bigmario.py CALL [CALL ...]"""
import sys
from collections import Counter

import numpy as np

cells, cols, enem = Counter(), Counter(), Counter()
for call in sys.argv[1:]:
    t = np.load(f"log/calls/{call}/trace.npz")
    pic = t["picture"]
    m = (pic == 3)
    for k, v in zip(*np.unique(m.reshape(len(pic), -1).sum(1), return_counts=True)):
        cells[int(k)] += int(v)
    ys, xs = np.nonzero(m.any(axis=1))
    for k, v in zip(*np.unique(xs, return_counts=True)):
        cols[int(k)] += int(v)
    for k, v in zip(*np.unique((pic == 2).reshape(len(pic), -1).sum(1), return_counts=True)):
        enem[int(k)] += int(v)
print("mario cells per map:", sorted(cells.items()))
print("mario columns:", sorted(cols.items()))
print("enemies per map:", sorted(enem.items()))
