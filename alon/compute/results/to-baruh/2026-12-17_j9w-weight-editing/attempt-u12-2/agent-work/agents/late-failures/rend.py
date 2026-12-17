"""Render frames of call 000 with crop and big scale.
python rend.py EP FROM TO [--every K] [--ncol N] [--scale S] [--rows r0:r1] [--cols c0:c1] --out NAME
Writes work/img/late-failures_NAME.png and prints step info (x, action, Q top3)."""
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
p.add_argument("--every", type=int, default=1)
p.add_argument("--scale", type=int, default=4)
p.add_argument("--ncol", type=int, default=6)
p.add_argument("--rows", default="0:84")
p.add_argument("--cols", default="0:84")
p.add_argument("--out", required=True)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, act, rnd, pic, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"], t["q"]
r0, r1 = map(int, a.rows.split(":"))
c0, c1 = map(int, a.cols.split(":"))
m = np.flatnonzero((ep == a.ep) & (step >= a.start) & (step <= a.end))[:: a.every]
imgs = [pic[i][r0:r1, c0:c1] for i in m]
for i in m:
    o = np.argsort(-q[i])
    print(f"step {step[i]} x {x[i]} act {NAMES[act[i]]}{'*RND' if rnd[i] else ''}  top: " +
          ", ".join(f"{NAMES[j]}={q[i][j]:.2f}" for j in o[:3]))
out = ROOT / "work" / "img"
name = f"late-failures_{a.out}.png"
write_png(out / name, tile(imgs, a.ncol, value=255), scale=a.scale)
print("wrote", out / name)
