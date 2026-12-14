"""Statistics: at which x is Mario in the columns >= COL?   colwhere.py COL CALL [CALL ...]"""
import sys
from collections import Counter

import numpy as np

col = int(sys.argv[1])
c = Counter()
for call in sys.argv[2:]:
    t = np.load(f"log/calls/{call}/trace.npz")
    pic, x = t["picture"], t["x_before"]
    xs = (pic == 3).any(axis=1)
    for i in np.flatnonzero(xs[:, col:].any(axis=1)):
        c[int(x[i]) // 100 * 100] += 1
print(f"x buckets where Mario is in column >= {col}:", sorted(c.items()))
