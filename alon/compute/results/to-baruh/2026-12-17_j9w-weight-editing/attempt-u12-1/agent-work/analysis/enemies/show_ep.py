"""Render pictures of one episode (steps FROM..TO-1) into work/analysis/enemies/img/NAME.png.
Usage: python work/analysis/enemies/show_ep.py EP FROM TO NAME [COLS] [SCALE] [ROW0] [ROW1] [COL0] [COL1] [CALL]
No contrast stretch (raw grey levels, slightly brightened) so that enemies (dark) stay comparable across tiles.
Prints one line per tile."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, montage, write_png, NAMES  # noqa: E402

a = sys.argv
e, lo, hi, name = int(a[1]), int(a[2]), int(a[3]), a[4]
cols = int(a[5]) if len(a) > 5 else 6
scale = int(a[6]) if len(a) > 6 else 4
r0 = int(a[7]) if len(a) > 7 else 12
r1 = int(a[8]) if len(a) > 8 else 84
c0 = int(a[9]) if len(a) > 9 else 0
c1 = int(a[10]) if len(a) > 10 else 84
call = int(a[11]) if len(a) > 11 else 0
res, tr = load_call(call)
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
imgs = []
for i in m:
    p = tr["picture"][i][r0:r1, c0:c1].astype(np.float32)
    imgs.append(np.clip((p - 20) * 1.4, 0, 255).astype(np.uint8))
out = HERE / "img"
out.mkdir(exist_ok=True)
write_png(out / f"{name}.png", montage(imgs, cols=cols, scale=scale, fill=255))
for k, i in enumerate(m):
    q = tr["q"][i]
    print(f"tile {k:2d}: step {tr['step'][i]} x {tr['x_before'][i]} action {NAMES[tr['action'][i]]}{'*' if tr['random'][i] else ''}"
          f" qmax {q.max():.1f}")
