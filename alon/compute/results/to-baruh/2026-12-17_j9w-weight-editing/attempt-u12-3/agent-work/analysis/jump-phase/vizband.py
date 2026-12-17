"""Tall crops of Mario's column band (+-10 cols) over rows R0..83, upscaled, box drawn.
python vizband.py NAME.png EP FROM TO [R0] [SCALE]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace  # noqa: E402
from png import montage, save_png, upscale  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
lab = np.load(OUT / "labels.npz") if (OUT / "labels.npz").is_file() else None
name, e, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
r0 = int(sys.argv[5]) if len(sys.argv) > 5 else 30
scale = int(sys.argv[6]) if len(sys.argv) > 6 else 6
rr = np.flatnonzero(t["episode"] == e)[a:b]
tiles = []
W = 10
for k, i in enumerate(rr):
    pic = t["picture"][i]
    pad = np.full((84, 84 + 2 * W, 3), 60, np.uint8)
    pad[:, W:W + 84] = np.stack([pic] * 3, -1)
    yb, yt = int(round(L["y"][i])), int(round(L["top"][i]))
    lo, hi = int(L["band_lo"][i]) + W, int(L["band_hi"][i]) + W
    q0, q1 = max(0, yt - 1), min(83, yb + 1)
    pad[q0, lo - 1:hi + 2] = (255, 0, 0)
    pad[q1, lo - 1:hi + 2] = (255, 0, 0)
    pad[q0:q1 + 1, lo - 1] = (255, 0, 0)
    pad[q0:q1 + 1, hi + 1] = (255, 0, 0)
    cc = (lo + hi) // 2
    crop = pad[r0:84, cc - 12:cc + 13].copy()
    # row ticks every 5 rows on the left edge (yellow at multiples of 10)
    for rr_ in range(r0, 84):
        if rr_ % 5 == 0:
            crop[rr_ - r0, 0] = (255, 255, 0) if rr_ % 10 == 0 else (0, 200, 255)
    tiles.append(upscale(crop, scale))
    ph = ""
    if lab is not None:
        ph = ["GROUND", "UP", "DOWN", "?"][int(lab["phase"][i])] if lab["phase"][i] >= 0 else "-"
    print(f"[{k:2d}] pos {a + k:4d} x {t['x_before'][i]:4d} act {NAMES[t['action'][i]]:6s}{'*' if t['random'][i] else ' '}"
          f" feet {L['y'][i]:4.0f} top {L['top'][i]:4.0f} conf {L['conf'][i]:5.1f} {ph}")
save_png(OUT / name, montage(tiles, cols=min(len(tiles), 8), pad=3, fill=255))
print("saved", OUT / name)
