"""Zoomed crops of the newest picture of selected decisions (CALL:EP:STEP). Crop rows R0:R1, cols C0:C1 of the
84x84 picture, scale S. Writes img/NAME.png.
Usage: python work/analysis/lateleft/ll16_zoom.py NAME COLS R0 R1 C0 C1 S CALL:EP:STEP [...]"""
import sys
import numpy as np
from lllib import load, NAMES, HERE
from util import write_png, montage

name, cols = sys.argv[1], int(sys.argv[2])
r0, r1, c0, c1, s = (int(v) for v in sys.argv[3:8])
items = [tuple(int(v) for v in t.split(":")) for t in sys.argv[8:]]
cache, imgs = {}, []
for k, (call, ep, step) in enumerate(items):
    if call not in cache:
        cache[call] = load(call)
    tr = cache[call]["tr"]
    i = np.flatnonzero((tr["episode"] == ep) & (tr["step"] == step))[0]
    print(f"tile {k}: c{call} e{ep} s{step} x {int(tr['x_before'][i])} action {NAMES[int(tr['action'][i])]}"
          f"{'*' if tr['random'][i] else ''}")
    imgs.append(tr["picture"][i][r0:r1, c0:c1])
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=cols, scale=s))
print("written", HERE / "img" / f"{name}.png")
