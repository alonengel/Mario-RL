"""Montage of full network inputs (4 pictures, oldest -> newest) for DOWN and UP rows of the SAME feet band near the
scroll column, so one can see what the conv layers get to work with. Random sample (seed fixed).
usage: s5_stacks.py LO HI N OUT.png"""
import sys

import numpy as np

from auclib import OUT, ROOT, load0
from font import draw_text

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import stack_index  # noqa: E402
from png import save_png, upscale  # noqa: E402

lo, hi, N, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
d, t = load0()
idx, valid, pos = stack_index(t)
near = (d["m"] >= 100) & (d["m"] <= 125) & (d["y"] >= lo) & (d["y"] < hi)
rng = np.random.default_rng(1)
K = 2
tiles = []
for p, name in ((2, "D"), (1, "U"), (0, "G")):
    cand = np.flatnonzero(near & (d["phase"] == p))
    if len(cand) == 0:
        continue
    pick = rng.choice(cand, min(N, len(cand)), replace=False)
    for j in pick:
        r = d["rows"][j]
        frames = [upscale(t["picture"][idx[r, k]], K) for k in range(4)]
        sep = np.full((84 * K, 3), 255, np.uint8)
        strip = np.concatenate([frames[0], sep, frames[1], sep, frames[2], sep, frames[3]], axis=1)
        img = np.zeros((strip.shape[0] + 14, strip.shape[1], 3), np.uint8)
        img[14:] = strip[..., None]
        # tick marks at cell-row boundaries 8r on the left edge of each frame
        for k in range(4):
            x0 = k * (84 * K + 3)
            for rr in range(0, 84, 8):
                img[14 + rr * K, x0:x0 + 4] = (255, 0, 0)
            # mark Mario's feet row in the newest frame only
        x0 = 3 * (84 * K + 3)
        yy = int(d["y"][j])
        img[14 + yy * K, x0 + int(d["m"][j] * 84 / 256 * K) - 6: x0 + int(d["m"][j] * 84 / 256 * K)] = (0, 255, 0)
        draw_text(img, f"{name} E{d['ep'][j]} S{d['step'][j]} X{d['x'][j]} Y{yy} Q{d['qmax'][j]:.0f}", 1, 2,
                  (255, 255, 0) if name == "D" else ((0, 255, 255) if name == "U" else (255, 255, 255)), k=2)
        tiles.append(img)
H = max(ti.shape[0] for ti in tiles)
W = tiles[0].shape[1]
cols = 2
rows_ = (len(tiles) + cols - 1) // cols
canvas = np.full((rows_ * (H + 6), cols * (W + 10), 3), 40, np.uint8)
for i, ti in enumerate(tiles):
    r, c = divmod(i, cols)
    canvas[r * (H + 6): r * (H + 6) + ti.shape[0], c * (W + 10): c * (W + 10) + W] = ti
save_png(OUT / out, canvas)
print("saved", out, len(tiles))
