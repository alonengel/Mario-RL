"""Labelled frame sheets (newest picture of each decision) -> work/analysis/far/img/NAME.png
Label line 1: step, x, action (* = random). Line 2: feet row, a_pref, qmax, camera.
Usage: python work/analysis/far/f02_frames.py CALL EP FROM TO NAME [COLS] [SCALE] [R0] [C0 C1]
(FROM/TO steps, TO exclusive; R0 = first picture row kept, default 12 = below the HUD; C0..C1 = picture columns kept)."""
import sys
import numpy as np
from farlib import load, write_png, draw_text, short, HERE, ep_rows

call, e, lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 6
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 3
r0 = int(sys.argv[8]) if len(sys.argv) > 8 else 12
c0 = int(sys.argv[9]) if len(sys.argv) > 9 else 0
c1 = int(sys.argv[10]) if len(sys.argv) > 10 else 84
res, tr, z = load(call)
m = ep_rows(tr, e, lo, hi)
tiles = []
for i in m:
    im = tr["picture"][i][r0:84, c0:c1]
    im = np.kron(im, np.ones((scale, scale), np.uint8))
    lab = np.zeros((14, im.shape[1]), np.uint8)
    a = tr["action"][i]
    txt = f"{tr['step'][i]} {tr['x_before'][i]} {short(a)}{'*' if tr['random'][i] else ''}"
    draw_text(lab, 1, 1, txt, 255, 1)
    txt2 = f"{z['mario_row_bottom'][i]} a{z['a_pref'][i]:+.1f} q{tr['q'][i].max():.0f} c{z['camera_x'][i]}"
    draw_text(lab, 8, 1, txt2, 200, 1)
    tiles.append(np.concatenate([im, lab], 0))
h, w = tiles[0].shape
rows = (len(tiles) + cols - 1) // cols
out = np.full((rows * (h + 2), cols * (w + 2)), 60, np.uint8)
for k, t in enumerate(tiles):
    r, c = divmod(k, cols)
    out[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = t
write_png(HERE / "img" / f"{name}.png", out)
print("wrote", HERE / "img" / f"{name}.png", len(tiles), "tiles")
