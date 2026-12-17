"""Render newest pictures of episode EP steps FROM..TO (exclusive) into work/analysis/stuck/img/NAME.png.
Usage: python work/analysis/stuck/show2.py CALL EP FROM TO NAME [COLS] [SCALE] [ROW0] [ROW1] [STRETCH 0/1]
Prints one line per tile with step, x, action, Q max, and state-table posture columns."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, montage, write_png, NAMES  # noqa: E402

call, e, lo, hi, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 6
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 4
r0 = int(sys.argv[8]) if len(sys.argv) > 8 else 0
r1 = int(sys.argv[9]) if len(sys.argv) > 9 else 84
do_stretch = int(sys.argv[10]) if len(sys.argv) > 10 else 0
res, tr = load_call(call)
z = dict(np.load(HERE.parent / "state" / f"state_{call:03d}.npz"))
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))


def stretch(im):
    im = im.astype(np.float32)
    lo_, hi_ = np.percentile(im, 1), np.percentile(im, 99.5)
    return np.clip((im - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8)


imgs = []
for i in m:
    im = tr["picture"][i][r0:r1]
    imgs.append(stretch(im) if do_stretch else im)
out = HERE / "img"
out.mkdir(exist_ok=True)
write_png(out / f"{name}.png", montage(imgs, cols=cols, scale=scale, fill=0))
for k, i in enumerate(m):
    print(f"tile {k:2d}: step {tr['step'][i]} x {tr['x_before'][i]} cam {z['camera_x'][i]} sx {z['mario_screen_x'][i]} "
          f"act {NAMES[tr['action'][i]]}{'*' if tr['random'][i] else ''} qmax {tr['q'][i].max():.2f} "
          f"feet {z['mario_row_bottom'][i]} dy {z['dy'][i]} on_ground {z['on_ground'][i]} can_jump {z['can_jump'][i]} "
          f"aheld {z['a_held_prev'][i]}")
