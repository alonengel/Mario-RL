"""Visual validation of the Mario position estimate: random zone frames with a red box at (top, mcol).
python work/analysis/pipe-zone/mp_validate.py SEED N --out NAME.png"""
import sys

import numpy as np

from mont import big_text
from pz import HERE, load_trace, montage, save_png, upscale

seed, n = int(sys.argv[1]), int(sys.argv[2])
out = sys.argv[sys.argv.index("--out") + 1]
t, _ = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
x = t["x_before"]
zone = np.flatnonzero((x >= 540) & (x <= 960) & np.isfinite(mp["top"]) & ~np.isin(x, [611, 612, 613, 812, 818, 722]))
if "--base" in sys.argv:  # only frames at the pipe-3/4 bases
    zone = np.flatnonzero(np.isin(x, [720, 721, 722, 896, 897, 898]) & np.isfinite(mp["top"]))
# avoid the long hop loops dominating: sample distinct (episode, x) pairs
rng = np.random.default_rng(seed)
pick = rng.choice(zone, size=n, replace=False)
tiles = []
for i in sorted(pick):
    s = 3
    img = np.repeat(upscale(t["picture"][i], s)[:, :, None], 3, axis=2).copy()
    r0, c0 = int(mp["top"][i]), int(np.floor(mp["mcol"][i]))
    y0, y1 = r0 * s, min(84, r0 + 7) * s
    x0, x1 = max(0, c0) * s, min(84, c0 + 5) * s
    img[y0:y1, x0:x0 + 1] = (255, 0, 0)
    img[y0:y1, x1 - 1:x1] = (255, 0, 0)
    img[y0:y0 + 1, x0:x1] = (255, 0, 0)
    img[y1 - 1:y1, x0:x1] = (255, 0, 0)
    e = int(t["episode"][i])
    p = int(i - np.flatnonzero(t["episode"] == e)[0])
    band = np.full((16, img.shape[1], 3), 30, np.uint8)
    big_text(band, f"E{e} P{p} X{int(x[i])} T{r0}", 2, 2, (255, 255, 255))
    tiles.append(np.concatenate([band, img], 0))
save_png(HERE / "img" / out, montage(tiles, cols=5))
print("saved", out)
