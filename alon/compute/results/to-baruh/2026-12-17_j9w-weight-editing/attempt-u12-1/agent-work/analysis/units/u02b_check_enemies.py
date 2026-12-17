"""Visual check of u02_enemies.py: draws enemy-like objects (white box) and other objects (dark box) on pictures.
Usage: python work/analysis/units/u02b_check_enemies.py NAME [SEED] [N]   (random rows that contain objects)
       python work/analysis/units/u02b_check_enemies.py NAME rows R1 R2 ...
Writes work/analysis/units/img/NAME.png and prints the tile list."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, montage, write_png  # noqa: E402

name = sys.argv[1]
res, tr = load_call(0)
E = dict(np.load(HERE / "enemies_000.npz"))
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
obj = E["obj"]
if len(sys.argv) > 2 and sys.argv[2] == "rows":
    rows = [int(a) for a in sys.argv[3:]]
else:
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    cand = np.unique(obj[:, 0].astype(int))
    rows = sorted(np.random.default_rng(seed).choice(cand, size=min(k, len(cand)), replace=False))
imgs = []
for i in rows:
    im = tr["picture"][i].astype(np.int32).copy()
    for o in obj[obj[:, 0] == i]:
        cc, top, bot, wd, en = o[1], int(o[2]), int(o[3]), int(o[4]), o[9] > 0
        c0, c1 = int(round(cc - wd / 2)) - 1, int(round(cc + wd / 2))
        c0, c1 = max(c0, 0), min(c1, 83)
        v = 255 if en else 0
        t0, b0 = max(top - 1, 0), min(bot + 1, 83)
        im[t0, c0:c1 + 1] = v
        im[b0, c0:c1 + 1] = v
        im[t0:b0 + 1, c0] = v
        im[t0:b0 + 1, c1] = v
    if z["found"][i]:
        mc = int(round(z["mario_col"][i]))
        im[z["mario_row_bottom"][i] + 1, max(mc - 2, 0):mc + 3] = 255   # white bar under Mario's feet
    imgs.append(np.clip(im[12:], 0, 255).astype(np.uint8))
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=6, scale=4, fill=0))
for t, i in enumerate(rows):
    os_ = obj[obj[:, 0] == i]
    desc = "; ".join(f"{'E' if o[9] else 'o'} c{o[1]:.0f} r{int(o[2])}-{int(o[3])} w{int(o[4])} n{int(o[5])} g{o[6]:.0f} d{o[7]:.2f} wh{o[8]:.2f}" for o in os_)
    print(f"tile {t:2d} row {i} x {tr['x_before'][i]} mario col {z['mario_col'][i]:.1f} feet {z['mario_row_bottom'][i]} "
          f"ahead {E['e_ahead_dcol'][i]:.1f} | {desc}")
