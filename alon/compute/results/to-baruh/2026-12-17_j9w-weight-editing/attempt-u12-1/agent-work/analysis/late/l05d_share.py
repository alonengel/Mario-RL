"""Diagnostic: sky share (l05 skymap) around the mid-block group top and the high-brick row, level x 1225-1290.
Usage: python work/analysis/late/l05d_share.py"""
import numpy as np
from latelib import HERE

sk = dict(np.load(HERE / "skymap.npz"))
share, cnt = sk["share"], sk["cnt"]
for r in range(40, 58):
    print(f"row {r}: " + " ".join(f"{share[r, x]:.2f}" if cnt[r, x] else "  - " for x in range(1224, 1292, 3)))
print("counts row 50:", cnt[50, 1224:1292:3].tolist())
for r in range(20, 36):
    print(f"row {r}: " + " ".join(f"{share[r, x]:.2f}" if cnt[r, x] else "  - " for x in range(1260, 1330, 3)))
