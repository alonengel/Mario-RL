"""Zoomed crops of recorded frames: python crop.py CALL EP FROM TO [--r0 R --r1 R --c0 C --c1 C --scale S --ncol N --out NAME]
Writes work/img/pits_<NAME>.png and prints step, x, action, maxQ, gap of each frame."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("ep", type=int)
p.add_argument("start", type=int)
p.add_argument("end", type=int)
p.add_argument("--r0", type=int, default=34)
p.add_argument("--r1", type=int, default=84)
p.add_argument("--c0", type=int, default=14)
p.add_argument("--c1", type=int, default=84)
p.add_argument("--scale", type=int, default=4)
p.add_argument("--ncol", type=int, default=6)
p.add_argument("--out", default="")
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / f"{a.call:03d}" / "trace.npz")
ep, step, x, act, rnd, pic, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"], t["q"]
m = np.flatnonzero((ep == a.ep) & (step >= a.start) & (step <= a.end))
imgs = []
for i in m:
    im = pic[i, a.r0:a.r1, a.c0:a.c1].copy()
    # mark column grid every 8 picture columns with a faint tick at the top row for orientation
    for c in range(0, a.c1 - a.c0):
        if (c + a.c0) % 8 == 0:
            im[0, c] = 255
    imgs.append(im)
    s = np.sort(q[i])[::-1]
    print(f"step {step[i]} x {x[i]} act {NAMES[act[i]]}{'*' if rnd[i] else ''} maxQ {q[i].max():.1f} gap {s[0]-s[1]:.2f}")
name = "pits_" + (a.out or f"c{a.call}e{a.ep:02d}_{a.start}-{a.end}") + ".png"
write_png(ROOT / "work" / "img" / name, tile(imgs, a.ncol), scale=a.scale)
print("wrote", name)
