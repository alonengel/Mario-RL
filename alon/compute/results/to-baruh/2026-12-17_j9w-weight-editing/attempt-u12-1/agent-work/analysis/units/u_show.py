"""Render the newest pictures of trace rows (or of an episode's steps) to work/analysis/units/img/NAME.png.
Usage: python work/analysis/units/u_show.py NAME rows R1 R2 ...        (trace row indices)
       python work/analysis/units/u_show.py NAME ep EP FROM TO        (steps FROM..TO-1 of episode EP)
Options via env-free trailing args are not supported; scale 4, 6 columns, rows 12..84, raw grey levels (no stretch).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, montage, write_png, NAMES  # noqa: E402

name, mode = sys.argv[1], sys.argv[2]
res, tr = load_call(0)
if mode == "rows":
    rows = [int(a) for a in sys.argv[3:]]
else:
    e, lo, hi = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    rows = list(np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi)))
imgs = []
for i in rows:
    im = tr["picture"][i][12:].copy()
    imgs.append(im)
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=6, scale=4, fill=0))
for k, i in enumerate(rows):
    print(f"tile {k:2d}: row {i} ep {tr['episode'][i]} step {tr['step'][i]} x {tr['x_before'][i]} "
          f"action {NAMES[tr['action'][i]]}{'*' if tr['random'][i] else ''} qmax {tr['q'][i].max():.2f}")
