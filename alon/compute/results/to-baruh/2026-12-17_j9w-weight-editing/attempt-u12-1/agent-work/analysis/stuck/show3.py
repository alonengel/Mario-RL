"""Zoomed crops of the newest pictures. Usage:
python work/analysis/stuck/show3.py CALL EP FROM TO NAME ROW0 ROW1 COL0 COL1 [COLS] [SCALE]
Writes work/analysis/stuck/img/NAME.png (contrast-stretched per tile)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, montage, write_png, NAMES  # noqa: E402

a = sys.argv[1:]
call, e, lo, hi, name = int(a[0]), int(a[1]), int(a[2]), int(a[3]), a[4]
r0, r1, c0, c1 = int(a[5]), int(a[6]), int(a[7]), int(a[8])
cols = int(a[9]) if len(a) > 9 else 6
scale = int(a[10]) if len(a) > 10 else 8
res, tr = load_call(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))


def stretch(im):
    im = im.astype(np.float32)
    lo_, hi_ = np.percentile(im, 1), np.percentile(im, 99.5)
    return np.clip((im - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8)


imgs = [stretch(tr["picture"][i][r0:r1, c0:c1]) for i in m]
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=cols, scale=scale, fill=0))
for k, i in enumerate(m):
    print(f"tile {k:2d}: step {tr['step'][i]} x {tr['x_before'][i]} action {NAMES[tr['action'][i]]}{'*' if tr['random'][i] else ''}")
