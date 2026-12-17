"""Montage of the newest picture of selected decisions. Each item is CALL:EP:STEP. Writes img/NAME.png (row-major,
COLS per row, 3x scale). Prints x, action, and a unit value per tile.
Usage: python work/analysis/lateleft/ll14_show.py NAME COLS UNIT CALL:EP:STEP [CALL:EP:STEP ...]"""
import sys
import numpy as np
from lllib import load, NAMES, HERE
from util import write_png, montage

name, cols, unit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
items = [tuple(int(v) for v in s.split(":")) for s in sys.argv[4:]]
cache = {}
imgs = []
for k, (call, ep, step) in enumerate(items):
    if call not in cache:
        cache[call] = load(call)
    d = cache[call]
    tr = d["tr"]
    i = np.flatnonzero((tr["episode"] == ep) & (tr["step"] == step))[0]
    p = d["pos"][i]
    val = d["pre"][p, unit] if p >= 0 else float("nan")
    print(f"tile {k}: c{call} e{ep} s{step} x {int(tr['x_before'][i])} action {NAMES[int(tr['action'][i])]}"
          f"{'*' if tr['random'][i] else ''} unit{unit} {val:.1f}")
    imgs.append(tr["picture"][i])
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=cols, scale=3))
print("written", HERE / "img" / f"{name}.png")
