"""Zoomed render of recorded frames: python zoom.py CALL EP FROM TO [--rows r0:r1] [--cols c0:c1] [--scale S] [--ncol N]
[--every K] [--out NAME]. Writes work/img/late-enemies_NAME.png. Prints step, x, action, Q gap for each frame.
A red mark on the bottom row of each tile shows the action (left/right) as colour: red = has A, blue = no A."""
import argparse
import sys

import numpy as np

from common import NAMES, ROOT, HAS_A, trace

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("ep", type=int)
p.add_argument("start", type=int)
p.add_argument("end", type=int)
p.add_argument("--rows", default="20:84")
p.add_argument("--cols", default="0:84")
p.add_argument("--scale", type=int, default=5)
p.add_argument("--ncol", type=int, default=4)
p.add_argument("--every", type=int, default=1)
p.add_argument("--out", default="")
a = p.parse_args()
t = trace(a.call)
r0, r1 = (int(v) for v in a.rows.split(":"))
c0, c1 = (int(v) for v in a.cols.split(":"))
m = np.flatnonzero((t["episode"] == a.ep) & (t["step"] >= a.start) & (t["step"] <= a.end))[:: a.every]
imgs = []
for i in m:
    g = t["picture"][i][r0:r1, c0:c1]
    rgb = np.stack([g, g, g], -1).copy()
    act = t["action"][i]
    col = (255, 0, 0) if HAS_A[act] else (0, 0, 255)
    rgb[-1, :, :] = col
    imgs.append(rgb)
    q = t["q"][i]
    o = np.argsort(-q)
    print(f"step {t['step'][i]} x {t['x_before'][i]} act {NAMES[act]}{' RANDOM' if t['random'][i] else ''} "
          f"| {NAMES[o[0]]} {q[o[0]]:.2f}, {NAMES[o[1]]} {q[o[1]]:.2f}, {NAMES[o[2]]} {q[o[2]]:.2f}")
name = a.out or f"c{a.call}e{a.ep}_{a.start}-{a.end}"
out = ROOT / "work" / "img" / f"late-enemies_{name}.png"
write_png(out, tile(imgs, a.ncol, pad=2, value=60), scale=a.scale)
print("wrote", out)
