"""Render frames of one episode: python show.py CALLDIR EPISODE FROM TO [EVERY] OUT.png
FROM/TO are positions in the episode's recorded decisions (negative = from the end)."""
import sys

import numpy as np

sys.path.insert(0, "work/scripts")
from png import grid, save_png  # noqa: E402

A = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
d, e, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
every = int(sys.argv[5]) if len(sys.argv) > 6 else 1
out = sys.argv[-1]
t = np.load(f"{d}/trace.npz")
rows = np.flatnonzero(t["episode"] == e)
sel = rows[a:b if b != 0 else None][::every]
frames = [(255 - np.clip(np.abs(t["picture"][i].astype(int) - 137) * 4, 0, 255)).astype(np.uint8) for i in sel]
for k, i in enumerate(sel):
    q = t["q"][i]
    o = np.argsort(-q)
    print(f"{k:3d} step {t['step'][i]:4d} x {t['x_before'][i]:4d} act {A[t['action'][i]]:6s}{'*' if t['random'][i] else ' '} "
          f"best {A[o[0]]}({q[o[0]]:.3f}) 2nd {A[o[1]]}({q[o[1]]:.3f}) 3rd {A[o[2]]}({q[o[2]]:.3f})")
save_png(out, grid(frames, ncol=min(8, len(frames)), scale=3))
