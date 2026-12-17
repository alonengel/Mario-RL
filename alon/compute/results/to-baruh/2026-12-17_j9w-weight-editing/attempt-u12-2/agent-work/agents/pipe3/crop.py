"""Render cropped, enlarged frames: python crop.py EP FROM TO [--r0 R --r1 R --c0 C --c1 C --scale S --ncol N --out NAME]
Draws a thin marker row under each frame (no annotation text available)."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
p = argparse.ArgumentParser()
p.add_argument("ep", type=int)
p.add_argument("start", type=int)
p.add_argument("end", type=int)
p.add_argument("--r0", type=int, default=36)
p.add_argument("--r1", type=int, default=76)
p.add_argument("--c0", type=int, default=0)
p.add_argument("--c1", type=int, default=84)
p.add_argument("--scale", type=int, default=5)
p.add_argument("--ncol", type=int, default=4)
p.add_argument("--every", type=int, default=1)
p.add_argument("--out", default="pipe3_crop.png")
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
m = np.flatnonzero((ep == a.ep) & (step >= a.start) & (step <= a.end))[:: a.every]
imgs = []
for i in m:
    im = pic[i, a.r0:a.r1, a.c0:a.c1].copy()
    # A-held indicator strip: 2 rows, white if action contains A, black otherwise; mid-gray if random
    strip = np.zeros((3, im.shape[1]), np.uint8)
    hasA = act[i] in (2, 4, 5, 7, 9)
    strip[:] = 255 if hasA else 0
    if rnd[i]:
        strip[1, :] = 128
    imgs.append(np.vstack([im, strip]))
    print(f"step {step[i]} x {x[i]} act {NAMES[act[i]]}{' RANDOM' if rnd[i] else ''}")
out = ROOT / "work" / "img"
write_png(out / a.out, tile(imgs, a.ncol, pad=2, value=60), scale=a.scale)
print("wrote", out / a.out)
