"""Render where units look: for each listed unit, the positive part of its 7x7 variance-share map (u03_dictionary.py)
painted over the picture of the row where the unit is most active (left tile) and the map alone (right tile).
Each grid cell is drawn over its receptive-field centre region (8x8 picture px around 8r+17.5, 8c+17.5).
Usage: python work/analysis/units/u13_maps.py NAME U1 U2 ...   -> work/analysis/units/img/NAME.png"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, montage, write_png  # noqa: E402

name = sys.argv[1]
ulist = [int(u) for u in sys.argv[2:]]
res, tr = load_call(0)
D = np.load(HERE / "dictionary.npz")
units = list(D["units"])
vs = D["var_share"]
H = tr["hidden"]
tiles = []
for u in ulist:
    k = units.index(u)
    i = int(np.argmax(H[:, u]))
    pic = tr["picture"][i].astype(np.float32)
    pic = (pic - pic.min()) / max(pic.max() - pic.min(), 1) * 255
    m = np.zeros((84, 84), np.float32)
    v = np.maximum(vs[k], 0)
    v = v / max(v.max(), 1e-9)
    for c in range(49):
        r, cc = divmod(c, 7)
        r0, c0 = 8 * r + 14, 8 * cc + 14
        m[r0:r0 + 8, c0:c0 + 8] = np.maximum(m[r0:r0 + 8, c0:c0 + 8], v[c])
    over = 0.55 * pic + 0.45 * 255 * m
    tiles.append(np.clip(over, 0, 255).astype(np.uint8))
    tiles.append((255 * m).astype(np.uint8))
    print(f"unit {u}: max activation {float(H[i, u]):.1f} at row {i} (ep {tr['episode'][i]} step {tr['step'][i]} x {tr['x_before'][i]})")
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", montage(tiles, cols=8, scale=3, fill=60))
