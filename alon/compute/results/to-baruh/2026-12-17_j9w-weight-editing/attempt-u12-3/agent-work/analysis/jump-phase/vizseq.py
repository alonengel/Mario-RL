"""Full-frame sequence montage with the locator box: python vizseq.py NAME.png EP FROM TO [COLS] [SCALE]
Box: red outline (top-1 .. feet+1 rows, band columns). Prints feet rows and phase labels if labels.npz exists."""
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
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 6
scale = int(sys.argv[6]) if len(sys.argv) > 6 else 3
rr = np.flatnonzero(t["episode"] == e)[a:b]
tiles = []
for k, i in enumerate(rr):
    pic = t["picture"][i]
    rgb = np.stack([pic] * 3, -1).astype(np.uint8)
    yb, yt = int(round(L["y"][i])), int(round(L["top"][i]))
    lo, hi = int(L["band_lo"][i]), int(L["band_hi"][i])
    r0, r1 = max(0, yt - 1), min(83, yb + 1)
    c0, c1 = max(0, lo - 1), min(83, hi + 1)
    rgb[r0, c0:c1 + 1] = (255, 0, 0)
    rgb[r1, c0:c1 + 1] = (255, 0, 0)
    rgb[r0:r1 + 1, c0] = (255, 0, 0)
    rgb[r0:r1 + 1, c1] = (255, 0, 0)
    tiles.append(upscale(rgb, scale))
    ph = ""
    if lab is not None:
        ph = ["GROUND", "UP", "DOWN", "?"][int(lab["phase"][i])] if lab["phase"][i] >= 0 else "-"
    print(f"[{k:2d}] pos {a + k:4d} x {t['x_before'][i]:4d} act {NAMES[t['action'][i]]:6s}{'*' if t['random'][i] else ' '}"
          f" feet {L['y'][i]:4.0f} top {L['top'][i]:4.0f} conf {L['conf'][i]:5.1f} {ph}")
save_png(OUT / name, montage(tiles, cols=cols, pad=3, fill=255))
print("saved", OUT / name)
