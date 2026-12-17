"""Annotated far-level map: the far panorama (f03) for level x 1500-2080 (2 px per level px horizontally, 4 px per
picture row vertically), with labelled ticks every 64 px, the static objects found by f04, where the enemies are first
seen (f10 / f14), and the max x of every death beyond x 1560 in calls 0-4 (arrows under the ground).
Output: work/analysis/far/img/far_map.png
Usage: python work/analysis/far/f15_mapimg.py
"""
import numpy as np
from farlib import write_png, draw_text, HERE

d = dict(np.load(HERE / "pano_far.npz"))
g = d["g"]
X0, X1 = 1500, 2080
R0 = 12
img = np.nan_to_num(g[:, X0:X1], nan=0).clip(0, 255).astype(np.uint8)
img = np.repeat(np.repeat(img, 4, axis=0), 2, axis=1)
H, W = img.shape
top = 40
out = np.full((top + H + 70, W), 25, np.uint8)
out[top:top + H] = img


def X(x):
    return int((x - X0) * 2)


def Y(row):
    return top + int((row - R0) * 4)


for x in range(X0 + (-X0) % 16, X1, 16):
    out[top + H:top + H + 3, X(x)] = 255
    if x % 64 == 0:
        out[top + H:top + H + 7, X(x)] = 255
        draw_text(out, top + H + 9, max(0, X(x) - 8), str(x), 255, 1)
labels = [(1600, 1632, 50, "BRICKS (star)"), (1696, 1712, 50, "?"), (1744, 1760, 50, "?"), (1744, 1760, 26, "?"),
          (1792, 1808, 50, "?"), (1888, 1904, 50, "BRICK"), (1936, 1984, 26, "BRICKS"), (1504, 1520, 50, "BRICK"),
          (1504, 1520, 26, "?")]
for a, b, row, t in labels:
    draw_text(out, Y(row) - 7, X(a), t, 255, 1)
# enemies first seen (top band)
ens = [(1703, "Koopa first seen 1697-1716", 2), (1828, "Goomba pair 1828/1850", 14),
       (1985, "Goomba pair 1985/2007", 2), (2054, "Goomba 2054", 14)]
for x, t, yy in ens:
    out[yy + 7:top, X(x)] = 255
    draw_text(out, yy, max(0, X(x) - 10), t, 255, 1)
# deaths (max x), calls 0-4
deaths = [(1659, "c2e21"), (1673, "c4e24"), (1674, "c4e4"), (1782, "c4e18"), (1792, "c0e2"), (1794, "c4e3"),
          (1794, "c4e10"), (1953, "c2e24")]
seen = {}
for x, t in deaths:
    k = seen.get(x // 8, 0)
    seen[x // 8] = k + 1
    yb = top + H + 20 + 8 * (k % 6)
    out[top + H + 14:yb, X(x)] = 200
    draw_text(out, yb, max(0, X(x) - 2), t, 200, 1)
write_png(HERE / "img" / "far_map.png", out)
print("wrote far_map.png", out.shape)
