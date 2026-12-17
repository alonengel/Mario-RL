"""goomba1: zoomed crops of trace pictures. python zoom.py OUT EP:STEP[,EP:STEP...] [--rows R0 R1] [--cols C0 C1] [--scale S] [--ncol N]
Writes work/img/goomba1_OUT.png. Each crop gets a thin bar on top whose brightness encodes nothing (separator only)."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("items")
p.add_argument("--rows", type=int, nargs=2, default=[30, 84])
p.add_argument("--cols", type=int, nargs=2, default=[0, 84])
p.add_argument("--scale", type=int, default=5)
p.add_argument("--ncol", type=int, default=6)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
imgs = []
for it in a.items.split(","):
    e, s = [int(v) for v in it.split(":")]
    i = np.flatnonzero((ep == e) & (step == s))[0]
    imgs.append(pic[i][a.rows[0]:a.rows[1], a.cols[0]:a.cols[1]])
    print(f"ep {e} step {s} x {x[i]} act {NAMES[act[i]]}{' RANDOM' if rnd[i] else ''}")
write_png(ROOT / "work" / "img" / f"goomba1_{a.out}.png", tile(imgs, a.ncol), scale=a.scale)
print("wrote", f"work/img/goomba1_{a.out}.png")
