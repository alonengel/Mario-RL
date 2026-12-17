"""Background: (a) which of the 64 output channels are ever active; (b) temporal structure of the first conv layer
(0.weight (32,4,8,8), frames oldest first): per-frame weight sums, energy split static (mean over frames) vs temporal
difference, sign of newest vs oldest; (c) PNG of all 32 filters (4 frames each). Writes s3_conv1.txt, conv1_filters.png."""
import numpy as np

from auclib import OUT, ROOT, load_weights
import sys
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import save_png, upscale  # noqa: E402

lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(ROOT / "work/cache/feat_000.npz")
F = z["feat"].astype(np.float32).reshape(-1, 64, 49)
act = (F > 0).mean((0, 2))
mean = F.mean((0, 2))
p95 = np.percentile(F.reshape(len(F), 64 * 49), 95, axis=0).reshape(64, 49).max(1)
alive = np.flatnonzero(act > 0)
P(f"active conv-3 channels ({len(alive)}): {alive.tolist()}")
for c in alive:
    P(f"  ch {c:2d}: fraction of (row,cell) > 0 = {act[c]:.3f}, mean {mean[c]:.3f}, max cell p95 {p95[c]:.2f}")

w = load_weights(ROOT / "base.npz")
W0, b0 = w["0.weight"].astype(np.float64), w["0.bias"]
P("\nconv1 filters: per-frame weight sums s0..s3 (oldest..newest), energy share of the frame-mean (static) part,"
  " corr(newest, oldest kernel), and corr(newest, previous)")
P(" f  bias    s0     s1     s2     s3   | static%  corr(3,0) corr(3,2) | type")
types = {}
for f in range(32):
    k = W0[f]
    s = k.sum((1, 2))
    mean_k = k.mean(0)
    e_static = 4 * (mean_k ** 2).sum()
    e_tot = (k ** 2).sum()
    c30 = np.corrcoef(k[3].ravel(), k[0].ravel())[0, 1]
    c32 = np.corrcoef(k[3].ravel(), k[2].ravel())[0, 1]
    st = e_static / e_tot
    if st > 0.75:
        ty = "static"
    elif c30 < -0.3:
        ty = "TEMPORAL-DIFF (newest vs oldest opposite)"
    else:
        ty = "mixed"
    types[f] = ty
    P(f"{f:2d} {b0[f]:+.3f} " + " ".join(f"{v:+.3f}" for v in s) + f" |  {100 * st:5.1f}   {c30:+.2f}    {c32:+.2f}   | {ty}")

# Image: each filter -> 4 frames 8x8, upscaled x5, diverging colours (red +, blue -), scaled per filter
tiles = []
for f in range(32):
    k = W0[f]
    a = np.abs(k).max()
    row = []
    for fr in range(4):
        v = k[fr] / a
        rgb = np.zeros((8, 8, 3))
        rgb[..., 0] = 255 * np.clip(1 + np.minimum(v, 0), 0, 1) * 1.0
        rgb[..., 1] = 255 * (1 - np.abs(v))
        rgb[..., 2] = 255 * np.clip(1 - np.maximum(v, 0), 0, 1)
        # white = 0, red = +, blue = -
        rgb[..., 0] = 255 * (1 - np.clip(-v, 0, 1))
        rgb[..., 2] = 255 * (1 - np.clip(v, 0, 1))
        rgb[..., 1] = 255 * (1 - np.abs(v))
        row.append(upscale(rgb.astype(np.uint8), 5))
    sep = np.full((40, 3, 3), 60, np.uint8)
    tiles.append(np.concatenate([row[0], sep, row[1], sep, row[2], sep, row[3]], axis=1))
th, tw = tiles[0].shape[:2]
cols = 4
rows_ = 8
img = np.full((rows_ * (th + 8) + 4, cols * (tw + 12) + 4, 3), 30, np.uint8)
for i, tl in enumerate(tiles):
    r, c = divmod(i, cols)
    y0, x0 = 4 + r * (th + 8), 4 + c * (tw + 12)
    img[y0:y0 + th, x0:x0 + tw] = tl
    # tick marks = filter id in binary dots above? keep simple: mark temporal-diff filters with a yellow bar
    if types[i].startswith("TEMPORAL"):
        img[y0 - 3:y0 - 1, x0:x0 + tw] = (255, 220, 0)
save_png(OUT / "conv1_filters.png", img)
P("\nconv1_filters.png: 32 filters in reading order (4 per row: filters 0-3, 4-7, ...), each = 4 frames oldest->newest,"
  " red = positive, blue = negative weight; yellow bar = TEMPORAL-DIFF type")
(OUT / "s3_conv1.txt").write_text("\n".join(lines), encoding="utf-8")
