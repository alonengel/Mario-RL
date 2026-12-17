"""Zoomed crops (picture rows R0:R1, cols C0:C1) of the newest picture of selected decisions, one montage row per
episode spec, written to work/analysis/g1/img/NAME.png.
Usage: python work/analysis/g1/g25_zoom.py CALL NAME R0 R1 C0 C1 EP:STEP,STEP,... [EP:STEP,...] [--scale 5]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, write_png, montage  # noqa: E402

args = sys.argv[1:]
scale = 5
if "--scale" in args:
    k = args.index("--scale"); scale = int(args[k + 1]); args = args[:k] + args[k + 2:]
call, name = int(args[0]), args[1]
r0, r1, c0, c1 = (int(v) for v in args[2:6])
res, tr = load_call(call)
imgs, ncols = [], 0
for spec in args[6:]:
    e, steps = spec.split(":")
    row = []
    for s in steps.split(","):
        i = np.flatnonzero((tr["episode"] == int(e)) & (tr["step"] == int(s)))
        if len(i):
            row.append(tr["picture"][i[0]][r0:r1, c0:c1])
    ncols = max(ncols, len(row))
    imgs.append(row)
flat = []
for row in imgs:
    flat += row + [np.full_like(row[0], 128)] * (ncols - len(row))
write_png(HERE / "img" / f"{name}.png", montage(flat, cols=ncols, scale=scale))
print("wrote", HERE / "img" / f"{name}.png")
