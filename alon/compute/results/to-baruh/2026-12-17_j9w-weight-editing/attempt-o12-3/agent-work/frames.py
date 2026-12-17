"""Dump pictures of one episode to a PNG grid.
python frames.py CALL EPISODE FIRST_STEP LAST_STEP OUT.png [ncol] [scale] [row0] [row1]
Steps are the trace 'step' values (inclusive). Prints one label line per frame in grid order.
Pictures are contrast-stretched; rows row0..row1 of the 84x84 picture are kept (default 20..84)."""
import sys

import numpy as np

sys.path.insert(0, "<packet>/work")
from png import grid, write_png

NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
call, e, s0, s1, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
ncol = int(sys.argv[6]) if len(sys.argv) > 6 else 6
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 4
r0 = int(sys.argv[8]) if len(sys.argv) > 8 else 20
r1 = int(sys.argv[9]) if len(sys.argv) > 9 else 84
t = np.load(f"<packet>/log/calls/{call:03d}/trace.npz")
m = (t["episode"] == e) & (t["step"] >= s0) & (t["step"] <= s1)
idx = np.flatnonzero(m)
frames = []
for i in idx:
    f = t["picture"][i][r0:r1].astype(np.float32)
    lo, hi = np.percentile(f, 1), np.percentile(f, 99.5)
    frames.append(np.clip((f - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8))
write_png(out, grid(frames, ncol, scale))
for j, i in enumerate(idx):
    q = t["q"][i]
    o = np.argsort(-q)
    print(f"[{j // ncol},{j % ncol}] step {t['step'][i]} x {t['x_before'][i]} act {NAMES[t['action'][i]]}"
          f"{'*' if t['random'][i] else ''}  best {NAMES[o[0]]} {q[o[0]]:.3f} 2nd {NAMES[o[1]]} {q[o[1]]:.3f}")
