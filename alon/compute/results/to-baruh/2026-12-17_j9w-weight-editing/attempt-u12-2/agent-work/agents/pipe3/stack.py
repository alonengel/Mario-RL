"""Render the 4-frame input stacks (oldest..newest) of several states, one row per state.
python stack.py EP:STEP[,EP:STEP...] --out NAME [--r0 --r1 --c0 --c1 --scale]"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

p = argparse.ArgumentParser()
p.add_argument("states")
p.add_argument("--out", default="pipe3_stack.png")
p.add_argument("--r0", type=int, default=30)
p.add_argument("--r1", type=int, default=76)
p.add_argument("--c0", type=int, default=20)
p.add_argument("--c1", type=int, default=70)
p.add_argument("--scale", type=int, default=5)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
idx = fz["idx"]
ep, step, pic = t["episode"], t["step"], t["picture"]
imgs = []
for tok in a.states.split(","):
    e, s = [int(v) for v in tok.split(":")]
    i = np.flatnonzero((ep == e) & (step == s))[0]
    for j in idx[i]:
        imgs.append(pic[j, a.r0:a.r1, a.c0:a.c1])
write_png(ROOT / "work" / "img" / a.out, tile(imgs, 4, pad=2, value=40), scale=a.scale)
print("wrote", a.out)
