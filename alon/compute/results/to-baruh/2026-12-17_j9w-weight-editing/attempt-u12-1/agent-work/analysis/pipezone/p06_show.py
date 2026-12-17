"""Render the newest pictures of decisions FROM..TO (inclusive) of one episode of a call into
work/analysis/pipezone/img/NAME.png (contrast-stretched, rows R0..R1, scaled). Prints a tile legend.
Usage: python p06_show.py CALL EP FROM TO NAME [COLS] [SCALE] [R0] [R1]"""
import sys
import numpy as np
from pzc import load, montage, write_png, SHORT, HERE, stretch

call, e, lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 8
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 3
r0 = int(sys.argv[8]) if len(sys.argv) > 8 else 12
r1 = int(sys.argv[9]) if len(sys.argv) > 9 else 84
res, tr, z = load(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] <= hi))
imgs = []
for i in m:
    im = stretch(tr["picture"][i][r0:r1]).copy()
    # tick mark at the top for random actions (white bar) and at the bottom-left for A held (black/white)
    if tr["random"][i]:
        im[0:2, :] = 255
    imgs.append(im)
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=cols, scale=scale, fill=0))
for k, i in enumerate(m):
    print(f"tile {k:2d}: step {tr['step'][i]} x {tr['x_before'][i]} act {SHORT[tr['action'][i]]}{'*' if tr['random'][i] else ''}"
          f" row {z['mario_row_bottom'][i]} {'G' if z['on_ground'][i] else ''}")
