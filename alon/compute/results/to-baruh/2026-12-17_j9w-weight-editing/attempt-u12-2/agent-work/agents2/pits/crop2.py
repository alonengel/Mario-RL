"""Zoomed crops with the tracker box drawn in red: python crop2.py CALL EP FROM TO [--out NAME --ncol N --scale S]"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png  # noqa: E402

from common import SHORT, trace  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("ep", type=int)
p.add_argument("start", type=int)
p.add_argument("end", type=int)
p.add_argument("--r0", type=int, default=30)
p.add_argument("--r1", type=int, default=84)
p.add_argument("--c0", type=int, default=14)
p.add_argument("--c1", type=int, default=84)
p.add_argument("--scale", type=int, default=4)
p.add_argument("--ncol", type=int, default=6)
p.add_argument("--out", default="")
a = p.parse_args()
t = trace(a.call)
tr = np.load(HERE / f"track_{a.call}.npz")
m = np.flatnonzero((t["episode"] == a.ep) & (t["step"] >= a.start) & (t["step"] <= a.end))
imgs = []
for i in m:
    g = t["picture"][i].astype(np.uint8)
    rgb = np.stack([g, g, g], -1)
    if np.isfinite(tr["top"][i]):
        r0, r1, c0, c1 = (int(tr[k][i]) for k in ("top", "bottom", "left", "right"))
        r0, r1, c0, c1 = max(r0 - 1, 0), min(r1 + 1, 83), max(c0 - 1, 0), min(c1 + 1, 83)
        for c in range(c0, c1 + 1):
            rgb[r0, c] = (255, 0, 0)
            rgb[r1, c] = (255, 0, 0)
        for r in range(r0, r1 + 1):
            rgb[r, c0] = (255, 0, 0)
            rgb[r, c1] = (255, 0, 0)
    # ground-top reference tick at row 72 on the left border
    rgb[72, 0:2] = (0, 255, 0)
    imgs.append(rgb[a.r0:a.r1, a.c0:a.c1])
    print(f"step {t['step'][i]} x {t['x_before'][i]} {SHORT[t['action'][i]]}{'*' if t['random'][i] else ''} "
          f"rows {tr['top'][i]:.0f}-{tr['bottom'][i]:.0f}")
name = "pits_" + (a.out or f"trk_c{a.call}e{a.ep:02d}_{a.start}-{a.end}") + ".png"
write_png(ROOT / "work" / "img" / name, tile(imgs, a.ncol), scale=a.scale)
print("wrote", name)
