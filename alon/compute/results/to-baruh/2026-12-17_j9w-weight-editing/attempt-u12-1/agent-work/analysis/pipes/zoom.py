"""Zoomed crops around Mario for consecutive decisions of one or more episodes (one episode per montage row).
Usage: python zoom.py CALL NAME EP:FROM:TO [EP:FROM:TO ...]
Crop: rows 26..80, columns centred on the predicted Mario column (-14..+26). Scale 5. A white tick at the
predicted column (top row) marks Mario."""
import sys
import numpy as np
from common import load, write_png, montage, SHORT, HERE

call, name = int(sys.argv[1]), sys.argv[2]
specs = [tuple(map(int, a.split(":"))) for a in sys.argv[3:]]
res, tr, z = load(call)
ep, st = tr["episode"], tr["step"]
L, R, T, B = 14, 26, 26, 80
imgs, ncol = [], max(t - f + 1 for _, f, t in specs)
for e, f, t in specs:
    for s in range(f, f + ncol):
        m = np.flatnonzero((ep == e) & (st == s))
        if not m.size or s > t:
            imgs.append(np.zeros((B - T, L + R), np.uint8))
            continue
        i = m[0]
        c = int(round(z["mario_col_pred"][i]))
        pic = np.pad(tr["picture"][i].astype(np.float32), ((0, 0), (L, R)), mode="edge")
        crop = pic[T:B, c: c + L + R]
        lo, hi = np.percentile(crop, 1), np.percentile(crop, 99.5)
        crop = np.clip((crop - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        crop[0, L] = 255
        imgs.append(crop)
        print(f"ep {e} s {s} x {tr['x_before'][i]} rowB {z['mario_row_bottom'][i]} act {SHORT[tr['action'][i]]}"
              f"{'*' if tr['random'][i] else ''}")
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=ncol, scale=5, fill=0))
