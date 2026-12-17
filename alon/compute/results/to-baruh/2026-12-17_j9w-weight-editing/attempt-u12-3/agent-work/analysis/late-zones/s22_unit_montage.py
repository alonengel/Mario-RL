"""Montage of HIGH-regime rows (calls 000 + 001) where a unit is strongly active, spread over x.
usage: python s22_unit_montage.py UNIT N OUT.png   (picks N rows with the largest activation, at most 2 per 50-px bin)"""
import sys

import numpy as np

from lz_common import HERE, ROOT, SHORT, exact_hidden, load_trace
from font import draw_text

sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from png import save_png, upscale, montage  # noqa: E402

u, N, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cand = []
data = {}
for call in (0, 1):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h, q = z["rows"], z["h"], z["q"]
    else:
        rows, h, q = exact_hidden(1)
    data[call] = t
    for j, r in enumerate(rows):
        if q[j].max() > 50 and h[j, u] > 0:
            cand.append((float(h[j, u]), call, int(r), int(t["x_before"][r])))
cand.sort(reverse=True)
used, pick = {}, []
for a, c, r, x in cand:
    b = x // 50
    if used.get(b, 0) >= 2:
        continue
    used[b] = used.get(b, 0) + 1
    pick.append((a, c, r, x))
    if len(pick) >= N:
        break
pick.sort(key=lambda p: p[3])
tiles = []
for a, c, r, x in pick:
    t = data[c]
    img = np.zeros((84 * 3 + 14, 84 * 3, 3), np.uint8)
    img[14:] = upscale(np.repeat(t["picture"][r][:, :, None], 3, axis=2), 3)
    draw_text(img, f"C{c} E{t['episode'][r]} X{x} U{a:.0f} {SHORT[t['action'][r]]}", 2, 2, (255, 255, 0), k=2)
    tiles.append(img)
save_png(HERE / out, montage(tiles, 6))
print("saved", out, len(tiles), [(c, int(data[c]["episode"][r]), x, round(a, 1)) for a, c, r, x in pick])
