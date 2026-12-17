"""Render pictures of a call's trace: python render.py CALL EP FROM TO [--every K] [--scale S] [--out NAME]
Steps are episode step numbers (as in summarize.py). Frames are tiled left-to-right, top-to-bottom."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from png import tile, write_png

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("ep", type=int)
p.add_argument("start", type=int)
p.add_argument("end", type=int)
p.add_argument("--every", type=int, default=1)
p.add_argument("--scale", type=int, default=3)
p.add_argument("--ncol", type=int, default=6)
p.add_argument("--out", default="")
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / f"{a.call:03d}" / "trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
m = np.flatnonzero((ep == a.ep) & (step >= a.start) & (step <= a.end))[:: a.every]
imgs = [pic[i] for i in m]
for i in m:
    print(f"step {step[i]} x {x[i]} act {NAMES[act[i]]}{' RANDOM' if rnd[i] else ''}")
out = ROOT / "work" / "img"
out.mkdir(exist_ok=True)
name = a.out or f"c{a.call:03d}_e{a.ep:02d}_{a.start}-{a.end}.png"
write_png(out / name, tile(imgs, a.ncol), scale=a.scale)
print("wrote", out / name)
