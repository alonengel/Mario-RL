"""Close-up crops (picture rows 12..83, cols 22..61, x3) of the 4 input pictures for call-001 rows changed by the
detector column, to judge by eye whether Mario is falling, rising or standing. usage: s19_spot001_crop.py GROUP OUT.png
GROUP: A (A->twin flips away from pipe bases) or C (up -> other)."""
import sys

import numpy as np

from auclib import NAMES, OUT, ROOT, load_trace
from font import draw_text

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import stack_index  # noqa: E402
from png import save_png, upscale  # noqa: E402

grp, out = sys.argv[1], sys.argv[2]
t1, _ = load_trace(1)
z = np.load(OUT / "flips_001.npz")
rows, h3, a_old, a_new, flip, other = z["rows"], z["h3"], z["a_old"], z["a_new"], z["flip"], z["other"]
idx, _v, _p = stack_index(t1)
x = t1["x_before"][rows]
qmax = t1["q"][rows].max(1)
near_pipe = (np.min(np.abs(x[:, None] - np.array([594, 722, 898])[None]), axis=1) <= 6)
if grp == "A":
    sel = np.flatnonzero(flip & ~near_pipe)
else:
    sel = np.flatnonzero(other & (a_old == 11))
K = 3
tiles = []
for j in sel[:16]:
    r = rows[j]
    fr = [upscale(t1["picture"][idx[r, k]][12:84, 22:62], K) for k in range(4)]
    sep = np.full((72 * K, 4), 255, np.uint8)
    strip = np.concatenate([fr[0], sep, fr[1], sep, fr[2], sep, fr[3]], axis=1)
    img = np.zeros((strip.shape[0] + 14, strip.shape[1], 3), np.uint8)
    img[14:] = strip[..., None]
    for k in range(4):  # ticks every 8 picture rows on the left of each frame (rows 16, 24, ...)
        x0 = k * (40 * K + 4)
        for rr in range(16, 84, 8):
            img[14 + (rr - 12) * K, x0:x0 + 5] = (255, 0, 0)
    lab = f"E{t1['episode'][r]} S{t1['step'][r]} X{x[j]} {NAMES[a_old[j]]}>{NAMES[a_new[j]]} H{h3[j]:.1f} Q{qmax[j]:.0f}"
    draw_text(img, lab, 1, 2, (255, 255, 0), k=2)
    tiles.append(img)
    print(lab)
H, W = tiles[0].shape[:2]
cols = 2
nr = (len(tiles) + cols - 1) // cols
canvas = np.full((nr * (H + 6), cols * (W + 10), 3), 40, np.uint8)
for i, ti in enumerate(tiles):
    rr, cc = divmod(i, cols)
    canvas[rr * (H + 6): rr * (H + 6) + H, cc * (W + 10): cc * (W + 10) + W] = ti
save_png(OUT / out, canvas)
