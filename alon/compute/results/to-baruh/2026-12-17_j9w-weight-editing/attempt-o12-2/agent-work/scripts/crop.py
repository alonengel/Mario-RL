"""Zoomed crop of trace pictures: python crop.py CALLDIR ROW_INDEX[,ROW_INDEX...] r0 r1 c0 c1 scale OUT.png
ROW_INDEX = global row in trace; or EP:K (k-th decision of episode, negative from end)."""
import sys

import numpy as np

sys.path.insert(0, "work/scripts")
from png import grid, save_png  # noqa: E402

d = sys.argv[1]
t = np.load(f"{d}/trace.npz")
ids = []
for s in sys.argv[2].split(","):
    if ":" in s:
        e, k = map(int, s.split(":"))
        ids.append(np.flatnonzero(t["episode"] == e)[k])
    else:
        ids.append(int(s))
r0, r1, c0, c1, sc = map(int, sys.argv[3:8])
frames = []
for i in ids:
    p = t["picture"][i][r0:r1, c0:c1].astype(int)
    frames.append((255 - np.clip(np.abs(p - 137) * 4, 0, 255)).astype(np.uint8))
    print(i, "ep", t["episode"][i], "step", t["step"][i], "x", t["x_before"][i])
save_png(sys.argv[8], grid(frames, ncol=min(6, len(frames)), scale=sc))
