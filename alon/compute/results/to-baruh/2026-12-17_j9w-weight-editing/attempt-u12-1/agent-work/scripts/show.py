"""Render the newest pictures of an episode's decisions FROM..TO into work/img/NAME.png.
Usage: python show.py CALL EP FROM TO NAME [COLS] [SCALE] [ROW0] [ROW1]
Contrast is stretched; rows ROW0..ROW1 of the 84x84 picture are kept (default 20..84)."""
import sys
from pathlib import Path
import numpy as np
from util import load_call, montage, write_png, NAMES, ROOT

call, e, lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 6
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 4
r0 = int(sys.argv[8]) if len(sys.argv) > 8 else 20
r1 = int(sys.argv[9]) if len(sys.argv) > 9 else 84
res, tr = load_call(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))


def stretch(im):
    im = im.astype(np.float32)
    lo_, hi_ = np.percentile(im, 1), np.percentile(im, 99.5)
    return np.clip((im - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8)


imgs = [stretch(tr["picture"][i][r0:r1]) for i in m]
out = ROOT / "work" / "img"
out.mkdir(exist_ok=True)
write_png(out / f"{name}.png", montage(imgs, cols=cols, scale=scale, fill=0))
for k, i in enumerate(m):
    print(f"tile {k:2d}: step {tr['step'][i]} x {tr['x_before'][i]} action {NAMES[tr['action'][i]]}{'*' if tr['random'][i] else ''}")
