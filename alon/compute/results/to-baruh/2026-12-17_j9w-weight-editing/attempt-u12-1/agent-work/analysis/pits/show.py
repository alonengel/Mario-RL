"""Render the newest pictures of decisions FROM..TO of one episode to work/analysis/pits/img/NAME.png.
Marks: pit edges (level x from pit_geometry.json, converted with the state-table camera) as dotted vertical lines at the
bottom rows; Mario's predicted column as a short tick at the top.
Usage: python show.py CALL EP FROM TO NAME [COLS] [SCALE]"""
import sys
import numpy as np
from pitlib import load, montage, write_png, HERE, PIT1, PIT2, SHORT

call, e, lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 6
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 3
res, tr, z = load(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
S = 256 / 84
imgs = []
for i in m:
    im = tr["picture"][i].astype(np.float32).copy()
    im = np.clip((im - 40) / (200 - 40) * 255, 0, 255)
    cam = z["camera_x"][i]
    for edge in (PIT1[0], PIT1[1], PIT2[0], PIT2[1]):
        j = (edge - cam + 0.5) / S - 0.5
        jj = int(round(j))
        if 0 <= jj < 84:
            im[60:84:2, jj] = 255
    jc = int(round(z["mario_col_pred"][i])) if np.isfinite(z["mario_col_pred"][i]) else -1
    if 0 <= jc < 84:
        im[12:15, jc] = 0
    imgs.append(im.astype(np.uint8))
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=cols, scale=scale, fill=0))
for k, i in enumerate(m):
    print(f"tile {k:2d}: step {tr['step'][i]} x {tr['x_before'][i]} cam {z['camera_x'][i]} feet {z['mario_row_bottom'][i]} "
          f"act {SHORT[tr['action'][i]]}{'*' if tr['random'][i] else ''} qmax {z['qmax'][i]:.1f} a_pref {z['a_pref'][i]:+.2f}")
