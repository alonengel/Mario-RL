"""Multi-row montage: one row per episode segment. python work/analysis/pipe-zone/rows.py "EP:FROM-TO[:STEP];EP:..."
    [--rows R0:R1] [--colsrange C0:C1] [--scale K] --out NAME.png
Each tile: crop + band (pos, x, action, Qmax, Mario top row). Action colour: green R-family, red L-family, white other;
cyan square = fresh A press, magenta = A held."""
import sys

import numpy as np

from mont import big_text
from pz import HAS_A, HAS_L, HAS_R, HERE, SHORT, load_trace, montage, save_png, upscale

argv = sys.argv[1:]
opts = {"--scale": "3", "--out": "rows.png", "--rows": "30:78", "--colsrange": "8:68"}
for k in list(opts):
    if k in argv:
        i = argv.index(k)
        opts[k] = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
spec = argv[0]
s = int(opts["--scale"])
r0, r1 = map(int, opts["--rows"].split(":"))
c0, c1 = map(int, opts["--colsrange"].split(":"))
t, _ = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
lines = []
for part in spec.split(";"):
    bits = part.split(":")
    e = int(bits[0])
    a, b = map(int, bits[1].split("-"))
    step = int(bits[2]) if len(bits) > 2 else 1
    rows = np.flatnonzero(t["episode"] == e)
    tiles = []
    for p in range(a, min(b + 1, len(rows)), step):
        i = rows[p]
        pic = upscale(t["picture"][i][r0:r1, c0:c1], s)
        h, w = pic.shape
        out = np.zeros((h + 30, w, 3), np.uint8)
        out[30:] = pic[:, :, None]
        out[:30] = 30
        act = int(t["action"][i])
        big_text(out, f"E{e} P{p} X{int(t['x_before'][i])}", 2, 2, (255, 255, 255))
        col = (90, 230, 90) if HAS_R[act] else (255, 80, 80) if HAS_L[act] else (255, 255, 255)
        txt = SHORT[act] + ("*" if t["random"][i] else "")
        big_text(out, txt, 16, 2, col)
        top = mp["top"][i]
        big_text(out, f"Q{int(round(float(t['q'][i].max())))} {'' if not np.isfinite(top) else int(top)}", 16,
                 2 + 8 * len(txt) + 14, (230, 230, 120))
        if HAS_A[act]:
            fresh = p == 0 or not HAS_A[int(t["action"][rows[p - 1]])]
            out[16:26, 2 + 8 * len(txt) + 2:2 + 8 * len(txt) + 10] = (0, 230, 230) if fresh else (230, 0, 230)
        tiles.append(out)
    lines.append(tiles)
ncol = max(len(x) for x in lines)
blank = np.full_like(lines[0][0], 60)
flat = []
for tl in lines:
    flat += tl + [blank] * (ncol - len(tl))
save_png(HERE / "img" / opts["--out"], montage(flat, cols=ncol))
print("saved", opts["--out"], len(lines), "rows x", ncol)
