"""For each live channel: the 36x36 receptive-field patches (newest frame) of its 6 strongest activations,
taken from different scenes (one per 60-px x bin). One row per channel. Writes work/img/conv-semantics_top_patches.png"""
import sys
import numpy as np
from common import load, ROOT

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import write_png

d = load()
F = d["feat"].reshape(-1, 64, 7, 7)
pic, x = d["picture"], d["x_before"]
ACT = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
K = 6
rows = []
for c in ACT:
    m = F[:, c].reshape(len(F), -1).astype(np.float32)
    best = m.max(1)
    pos = m.argmax(1)
    xb = x // 60
    order = np.argsort(-best)
    used, picks = set(), []
    for i in order:
        if xb[i] in used:
            continue
        used.add(xb[i])
        picks.append(i)
        if len(picks) == K:
            break
    patches = []
    for i in picks:
        r, col = divmod(int(pos[i]), 7)
        p = pic[i, 8 * r:8 * r + 36, 8 * col:8 * col + 36].copy()
        p[0, :] = 255  # white top line marks the patch
        patches.append(p)
    print(f"ch{c:2d}: " + ", ".join(f"x{x[i]} (r{divmod(int(pos[i]), 7)[0]},c{divmod(int(pos[i]), 7)[1]}) {best[i]:.1f}" for i in picks))
    rows.append(np.concatenate([np.pad(p, ((1, 1), (1, 1)), constant_values=60) for p in patches], 1))
img = np.concatenate(rows, 0)
write_png(ROOT / "work" / "img" / "conv-semantics_top_patches.png", img, scale=3)
print("wrote", img.shape)
