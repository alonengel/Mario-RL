"""Zoomed crops (picture rows Y0..Y1, cols X0..X1) of an episode range:
python s1_crop.py EP FROMPOS TOPOS OUTNAME [cols] [scale] [Y0 Y1 X0 X1]"""
import sys
from fg import *  # noqa
from mont import text_img, save
from png import upscale

e, a0, a1, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 6
scale = int(sys.argv[6]) if len(sys.argv) > 6 else 6
y0, y1, x0, x1 = (int(v) for v in sys.argv[7:11]) if len(sys.argv) > 10 else (40, 84, 20, 84)
t, res, w = load_all()
r = ep_rows(t, e)
a1 = min(a1, len(r) - 1)
tiles = []
for p in range(a0, a1 + 1):
    i = r[p]
    pic = t["picture"][i][y0:y1, x0:x1]
    rgb = np.repeat(pic[:, :, None], 3, axis=2)
    big = upscale(rgb, scale)
    # tick marks every 10 picture columns/rows (red) on the borders
    for c in range(x0, x1):
        if c % 10 == 0:
            big[:2, (c - x0) * scale] = (255, 0, 0)
    for rr in range(y0, y1):
        if rr % 10 == 0:
            big[(rr - y0) * scale, :2] = (255, 0, 0)
    lab = f"{p} x{t['x_before'][i]} {SHORT[t['action'][i]]}{'*' if t['random'][i] else ''} Q{t['q'][i].max():.0f}"
    li = text_img(lab, 2)
    strip = np.zeros((li.shape[0], big.shape[1], 3), np.uint8)
    strip[:, :min(big.shape[1], li.shape[1])] = li[:, :big.shape[1]]
    tiles.append(np.concatenate([strip, big], 0))
out = HERE / name
save(out, tiles, cols)
print("saved", out, len(tiles), "tiles")
