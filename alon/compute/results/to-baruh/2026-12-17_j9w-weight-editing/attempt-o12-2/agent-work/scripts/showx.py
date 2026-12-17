"""Render the first frame where an episode is in [X0, X1] for a list of episodes.
python showx.py CALLDIR X0 X1 EP1,EP2,... OUT.png"""
import sys

import numpy as np

sys.path.insert(0, "work/scripts")
from png import grid, save_png  # noqa: E402

d, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
eps = [int(s) for s in sys.argv[4].split(",")]
t = np.load(f"{d}/trace.npz")
frames = []
for e in eps:
    rows = np.flatnonzero(t["episode"] == e)
    k = np.flatnonzero((t["x_before"][rows] >= x0) & (t["x_before"][rows] <= x1))
    if not len(k):
        continue
    i = rows[k[0]]
    print("ep", e, "k", k[0], "x", t["x_before"][i])
    frames.append((255 - np.clip(np.abs(t["picture"][i].astype(int) - 137) * 4, 0, 255)).astype(np.uint8))
save_png(sys.argv[5], grid(frames, ncol=min(4, len(frames)), scale=3))
