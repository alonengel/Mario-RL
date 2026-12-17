"""Where does a unit fire (calls 000 + 001, exact hidden)? usage: python s18_unit_where.py U [THRESH]
Prints rows-above-threshold counts per 50-px x bin and per regime, and the episodes involved."""
import sys

import numpy as np

from lz_common import HERE

u = int(sys.argv[1])
th = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
z = np.load(HERE / "pooled_hidden.npz")
H, X, QM, C = z["H"], z["X"], z["QM"], z["CALL"]
on = H[:, u] > th
print(f"unit {u}: rows > {th}: {int(on.sum())} of {len(on)}; by regime LOW/MID/HIGH:",
      int((on & (QM <= 5)).sum()), int((on & (QM > 5) & (QM <= 50)).sum()), int((on & (QM > 50)).sum()))
bins = {}
for a in range(0, 1800, 50):
    s = on & (X >= a) & (X < a + 50)
    if s.any():
        bins[a] = (int(s.sum()), float(H[s, u].mean()))
print("x bins (count, mean when on):", bins)
