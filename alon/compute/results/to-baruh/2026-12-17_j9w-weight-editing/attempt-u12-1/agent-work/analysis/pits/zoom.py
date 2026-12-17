"""Zoomed crops around Mario (columns mario_col_pred-12 .. +36, rows 36..84) for decisions FROM..TO of one episode.
Pit edges: dotted vertical lines in the ground rows. Writes work/analysis/pits/img/NAME.png.
Usage: python zoom.py CALL EP FROM TO NAME [COLS] [SCALE]"""
import sys
import numpy as np
from pitlib import load, montage, write_png, HERE, PIT1, PIT2, SHORT

call, e, lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 6
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 5
res, tr, z = load(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
S = 256 / 84
W0, W1, R0, R1 = 12, 36, 36, 84
imgs = []
for i in m:
    im = tr["picture"][i].astype(np.float32).copy()
    im = np.clip((im - 40) / (200 - 40) * 255, 0, 255)
    cam = z["camera_x"][i]
    for edge in (PIT1[0], PIT1[1], PIT2[0], PIT2[1]):
        jj = int(round((edge - cam + 0.5) / S - 0.5))
        if 0 <= jj < 84:
            im[70:84:2, jj] = 255
    jc = int(round(z["mario_col_pred"][i])) if np.isfinite(z["mario_col_pred"][i]) else 20
    pad = np.full((84, 84 + W0 + W1), 0, np.float32)
    pad[:, W0:W0 + 84] = im
    crop = pad[R0:R1, jc:jc + W0 + W1]
    imgs.append(crop.astype(np.uint8))
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=cols, scale=scale, fill=0))
for k, i in enumerate(m):
    print(f"tile {k:2d}: step {tr['step'][i]} x {tr['x_before'][i]} feet {z['mario_row_bottom'][i]} "
          f"act {SHORT[tr['action'][i]]}{'*' if tr['random'][i] else ''} a_pref {z['a_pref'][i]:+.2f}")
