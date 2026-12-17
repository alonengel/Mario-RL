"""Background scenery (hills, bushes) beyond x 850 from the late sky map: level-x runs where rows 66-71 (just above
the ground) are mostly non-sky, and the top row of each run (hills are taller than bushes). Background only: Mario and
enemies pass in front of it, but object detection is weaker there.
Usage: python work/analysis/late/l03b_background.py"""
import numpy as np
from latelib import HERE

sk = dict(np.load(HERE / "skymap.npz"))
share, cnt = np.nan_to_num(sk["share"], nan=1.0), sk["cnt"]
x0, x1 = 850, 1910
band = share[66:72, x0:x1].mean(0) < 0.5
i = 0
while i < len(band):
    if band[i]:
        j = i
        while j + 1 < len(band) and band[j + 1]:
            j += 1
        if j - i >= 6:
            col = share[30:72, x0 + i:x0 + j + 1].mean(1) < 0.5
            top = 30 + int(np.flatnonzero(col)[0]) if col.any() else -1
            print(f"x {x0 + i}-{x0 + j}: top row {top}")
        i = j + 1
    else:
        i += 1
