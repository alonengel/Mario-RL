"""crop.py CALL EP FROM TO R0 R1 C0 C1 [--scale S --ncol N --out NAME]: zoomed crops of recorded pictures."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from png import tile, write_png  # noqa: E402

from common import ROOT, SHORT, load_call  # noqa: E402

p = argparse.ArgumentParser()
for k in ("call", "ep", "start", "end", "r0", "r1", "c0", "c1"):
    p.add_argument(k, type=int)
p.add_argument("--scale", type=int, default=5)
p.add_argument("--ncol", type=int, default=8)
p.add_argument("--out", default="")
a = p.parse_args()
d = load_call(a.call, feat=False)
m = np.flatnonzero((d["episode"] == a.ep) & (d["step"] >= a.start) & (d["step"] <= a.end))
imgs = []
for i in m:
    im = d["picture"][i][a.r0:a.r1, a.c0:a.c1].copy()
    imgs.append(im)
    print(f"step {d['step'][i]} x {d['x_before'][i]} act {SHORT[d['action'][i]]}{'*' if d['random'][i] else ''}")
name = a.out or f"pipe3-scroll-clock_crop_c{a.call}_e{a.ep}_{a.start}-{a.end}.png"
write_png(ROOT / "work" / "img" / name, tile(imgs, a.ncol, pad=2, value=255), scale=a.scale)
print("wrote", name)
