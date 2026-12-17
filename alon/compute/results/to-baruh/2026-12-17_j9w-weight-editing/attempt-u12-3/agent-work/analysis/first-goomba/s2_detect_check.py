"""Overlay detections on crops for visual validation: python s2_detect_check.py EP FROM TO OUT [cols]"""
import sys
from fg import *  # noqa
from mont import text_img, save
from png import upscale
from detect import goomba_cols, mario_air

e, a0, a1, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 6
t, res, w = load_all()
r = ep_rows(t, e)
a1 = min(a1, len(r) - 1)
tiles = []
y0, y1, x0, x1, sc = 30, 80, 20, 84, 5
for p in range(a0, a1 + 1):
    i = r[p]
    pic = t["picture"][i]
    g = goomba_cols(pic)
    mb = mario_air(pic)
    rgb = np.repeat(pic[:, :, None], 3, axis=2).copy()
    for c in g:
        rgb[74:76, max(0, c - 2):c + 3] = (0, 120, 255)
    if mb:
        ra, rb, ca, cb, n = mb
        rgb[min(83, rb + 1), ca:cb + 1] = (255, 0, 0)
    crop = upscale(rgb[y0:y1, x0:x1], sc)
    lab = (f"{p} x{t['x_before'][i]} {SHORT[t['action'][i]]}{'*' if t['random'][i] else ''} "
           f"G{g[0] if g else '-'} M{mb[1] if mb else '-'}")
    li = text_img(lab, 2)
    strip = np.zeros((li.shape[0], crop.shape[1], 3), np.uint8)
    strip[:, :min(crop.shape[1], li.shape[1])] = li[:, :crop.shape[1]]
    tiles.append(np.concatenate([strip, crop], 0))
    print(p, t["x_before"][i], SHORT[t["action"][i]], "goomba", g, "mario_air", mb)
save(HERE / name, tiles, cols)
