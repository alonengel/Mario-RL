"""Render frames take-off-1 .. take-off+K of chosen jumps (one jump per montage row), contrast stretched.
Usage: python show_jumps.py CALL NAME K EP:STEP [EP:STEP ...]
Writes work/analysis/pipes/img/NAME.png and prints the tile legend."""
import sys
import numpy as np
from common import load, write_png, montage, SHORT, HERE

call, name, K = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
pairs = [tuple(map(int, a.split(":"))) for a in sys.argv[4:]]
res, tr, z = load(call)
ep, st = tr["episode"], tr["step"]


def stretch(im):
    im = im.astype(np.float32)
    lo, hi = np.percentile(im, 1), np.percentile(im, 99.5)
    return np.clip((im - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


imgs = []
for e, s in pairs:
    for k in range(-1, K + 1):
        m = np.flatnonzero((ep == e) & (st == s + k))
        if m.size:
            i = m[0]
            imgs.append(stretch(tr["picture"][i][14:84]))
            print(f"ep {e} step {s+k} x {tr['x_before'][i]} rowB {z['mario_row_bottom'][i]} act {SHORT[tr['action'][i]]}"
                  f"{'*' if tr['random'][i] else ''} a_pref {z['a_pref'][i]:+.2f}")
        else:
            imgs.append(np.zeros((70, 84), np.uint8))
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=K + 2, scale=3, fill=0))
