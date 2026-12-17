"""Zoomed crops around Mario for decisions FROM..TO of one episode: columns [mario_col_pred - L, mario_col_pred + R],
rows R0..R1, scale S. Raw grey values (no stretch) so Goombas (dark) and Mario are comparable. A white bar on top marks a
random action; a short black bar on the bottom-left marks an A-holding action.
Usage: python p07_zoom.py CALL EP FROM TO NAME [COLS] [SCALE] [L] [R] [R0] [R1]"""
import sys
import numpy as np
from pzc import load, montage, write_png, SHORT, HERE, HOLDS_A

call, e, lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 8
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 5
L = int(sys.argv[8]) if len(sys.argv) > 8 else 14
R = int(sys.argv[9]) if len(sys.argv) > 9 else 26
r0 = int(sys.argv[10]) if len(sys.argv) > 10 else 30
r1 = int(sys.argv[11]) if len(sys.argv) > 11 else 78
res, tr, z = load(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] <= hi))
imgs = []
W = L + R
for i in m:
    c = int(round(z["mario_col_pred"][i]))
    pic = tr["picture"][i]
    im = np.zeros((r1 - r0, W), np.uint8)
    for j in range(W):
        cc = c - L + j
        if 0 <= cc < 84:
            im[:, j] = pic[r0:r1, cc]
    if tr["random"][i]:
        im[0, :] = 255
    if HOLDS_A[tr["action"][i]]:
        im[-1, :6] = 0
        im[-2, :6] = 0
    imgs.append(im)
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=cols, scale=scale, fill=255))
for k, i in enumerate(m):
    print(f"tile {k:2d}: step {tr['step'][i]} x {tr['x_before'][i]} act {SHORT[tr['action'][i]]}{'*' if tr['random'][i] else ''}"
          f" row {z['mario_row_bottom'][i]} {'G' if z['on_ground'][i] else ''} col {z['mario_col_pred'][i]:.1f}")
