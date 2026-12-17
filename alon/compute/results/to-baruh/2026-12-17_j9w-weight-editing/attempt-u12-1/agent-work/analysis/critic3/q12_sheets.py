"""Picture sheets of recorded decisions (newest 84x84 frame of each observation), one row per segment.
Each frame gets a 3-pixel top bar: white = the recorded action holds A, mid-grey = Left without A, black = other; a
small black/white tick at the bottom marks Mario's predicted column (state table).
Usage: python work/analysis/critic3/q12_sheets.py NAME CALL:EP:S0-S1 [CALL:EP:S0-S1 ...] [--scale K]
Writes img/NAME.png and prints the frame list (call, ep, step, x, action)."""
import sys

import numpy as np

from q00_lib import HERE, ROOT, load_call, write_png, montage, SH, HA, HL

args = [a for a in sys.argv[1:] if not a.startswith("--")]
scale = 3
crop = None
if "--scale" in sys.argv:
    scale = int(sys.argv[sys.argv.index("--scale") + 1])
    args.remove(str(scale))
if "--crop" in sys.argv:  # --crop R0:R1:C0:C1
    cs = sys.argv[sys.argv.index("--crop") + 1]
    args.remove(cs)
    crop = [int(v) for v in cs.split(":")]
name, segs = args[0], args[1:]
cache = {}
imgs, ncol = [], 0
rows_txt = []
for seg in segs:
    c, e, ss = seg.split(":")
    c, e = int(c), int(e)
    s0, s1 = (int(v) for v in ss.split("-"))
    if c not in cache:
        _, tr = load_call(c)
        z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{c:03d}.npz"))
        cache[c] = (tr, z)
    tr, z = cache[c]
    m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= s0) & (tr["step"] <= s1))
    row = []
    txt = []
    for i in m:
        p = tr["picture"][i].copy()
        a = int(tr["action"][i])
        p[:3, :] = 255 if HA[a] else (128 if HL[a] else 0)
        col = z["mario_col_pred"][i]
        if np.isfinite(col):
            cc = int(round(col))
            if 0 <= cc < 84:
                p[81:84, cc] = 0 if p[82, cc] > 128 else 255
        if crop:
            bar = p[:3, crop[2]:crop[3]].copy()
            p = p[crop[0]:crop[1], crop[2]:crop[3]].copy()
            p[:3, :] = bar
        row.append(p)
        txt.append(f"s{tr['step'][i]} x{tr['x_before'][i]} {SH[a]}{'*' if tr['random'][i] else ''}")
    rows_txt.append(f"c{c} e{e}: " + " | ".join(txt))
    imgs.append(row)
    ncol = max(ncol, len(row))
flat = []
shape = imgs[0][0].shape
for row in imgs:
    flat += row + [np.full(shape, 128, np.uint8)] * (ncol - len(row))
write_png(HERE / "img" / f"{name}.png", montage(flat, cols=ncol, scale=scale))
print(f"img/{name}.png ({len(imgs)} rows x {ncol} frames)")
print("\n".join(rows_txt))
