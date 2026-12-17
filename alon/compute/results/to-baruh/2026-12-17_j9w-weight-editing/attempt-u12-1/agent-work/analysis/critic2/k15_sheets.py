"""Picture sheets (newest frame of each decision, one row per game segment) for visual checks.
Usage: python work/analysis/critic2/k15_sheets.py NAME CALL:EP:FROM:TO [CALL:EP:FROM:TO ...] [--crop R0 R1 C0 C1] [--scale S]
Writes work/analysis/critic2/img/NAME.png; prints the row legend (call, game, steps, x, recorded actions)."""
import sys

import numpy as np

from k00_lib import load_call, write_png, montage, HERE, SH

args = sys.argv[1:]
crop, scale = None, 2
if "--crop" in args:
    k = args.index("--crop")
    crop = [int(v) for v in args[k + 1:k + 5]]
    args = args[:k] + args[k + 5:]
if "--scale" in args:
    k = args.index("--scale")
    scale = int(args[k + 1])
    args = args[:k] + args[k + 2:]
name = args[0]
segs = [tuple(int(v) for v in s.split(":")) for s in args[1:]]
ncol = max(t - f + 1 for _, _, f, t in segs)
imgs = []
cache = {}
for call, ep, f, t in segs:
    if call not in cache:
        cache[call] = load_call(call)[1]
    tr = cache[call]
    m = np.flatnonzero((tr["episode"] == ep) & (tr["step"] >= f) & (tr["step"] <= t))
    row = [tr["picture"][i] for i in m]
    if crop:
        row = [p[crop[0]:crop[1], crop[2]:crop[3]] for p in row]
    shape = row[0].shape
    row += [np.full(shape, 128, np.uint8)] * (ncol - len(row))
    imgs.extend(row)
    print(f"row: call {call} e{ep} s{f}-{t}: " + " ".join(
        f"{tr['x_before'][i]}:{SH[tr['action'][i]]}{'*' if tr['random'][i] else ''}" for i in m))
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=ncol, scale=scale))
print(f"wrote img/{name}.png")
