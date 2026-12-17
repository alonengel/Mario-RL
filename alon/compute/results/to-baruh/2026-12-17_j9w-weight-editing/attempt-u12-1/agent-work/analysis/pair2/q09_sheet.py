"""Picture sheets (newest frame of each decision), zoomed on a column range, with a label strip per frame.
Usage: python work/analysis/pair2/q09_sheet.py NAME CALL:EP:S0-S1 [CALL:EP:S0-S1 ...] [--cols C0 C1] [--rows R0 R1]
       [--scale K] [--per N]
Each group becomes one row of the sheet (up to N frames per row, default 8). Labels: step, x, recorded action (*
random), try4 greedy, dc1, msx. Writes img/NAME.png."""
import sys

import numpy as np

from q00_lib import HERE, ROOT, load_call, SH, write_png

sys.path.insert(0, str(ROOT / "work" / "analysis" / "late"))
from latelib import draw_text  # noqa: E402

args = sys.argv[1:]
name = args[0]
opts = {"--cols": (0, 84), "--rows": (0, 84)}
scale, per = 3, 8
specs = []
i = 1
while i < len(args):
    a = args[i]
    if a in opts:
        opts[a] = (int(args[i + 1]), int(args[i + 2]))
        i += 3
    elif a == "--scale":
        scale = int(args[i + 1])
        i += 2
    elif a == "--per":
        per = int(args[i + 1])
        i += 2
    else:
        specs.append(a)
        i += 1
c0, c1 = opts["--cols"]
r0, r1 = opts["--rows"]
cache = {}
tiles = []
for spec in specs:
    call, ep, rng = spec.split(":")
    call, ep = int(call), int(ep)
    s0, s1 = (int(v) for v in rng.split("-"))
    if call not in cache:
        res, tr = load_call(call)
        c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
        z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
        cache[call] = (tr, c, z)
    tr, c, z = cache[call]
    rowpos = {int(r): k for k, r in enumerate(c["rows"])}
    group = []
    for s in range(s0, s1 + 1):
        idx = np.flatnonzero((tr["episode"] == ep) & (tr["step"] == s))
        if not len(idx):
            continue
        r = int(idx[0])
        pic = tr["picture"][r][r0:r1, c0:c1]
        big = np.kron(pic, np.ones((scale, scale), dtype=np.uint8))
        k = rowpos.get(r)
        g4 = SH[int(c["Q4"][k].argmax())] if k is not None else "?"
        dc1 = c["dc1"][k] if k is not None else np.nan
        # font has digits, a few capitals and x s * - + / = . ^ v: label = CALL/EP sSTEP xX ; REC G=try4 D=dc1 P=msx
        lab1 = f"{call}/{ep} s{s} x{tr['x_before'][r]}"
        dtxt = "-" if not np.isfinite(dc1) else f"{dc1:.0f}"
        lab2 = f"{SH[tr['action'][r]]}{'*' if tr['random'][r] else ''} G{g4} D{dtxt} P{z['mario_screen_x'][r]}"
        strip = np.full((26, big.shape[1]), 255, dtype=np.uint8)
        draw_text(strip, 1, 1, lab1, 0, scale=2)
        draw_text(strip, 13, 1, lab2, 0, scale=2)
        group.append(np.vstack([strip, big]))
    for j in range(0, len(group), per):
        tiles.append(group[j:j + per])
h = max(t.shape[0] for row in tiles for t in row)
w = max(t.shape[1] for row in tiles for t in row)
sep = 3
H = len(tiles) * (h + sep)
W = per * (w + sep)
out = np.full((H, W), 128, dtype=np.uint8)
for ri, row in enumerate(tiles):
    for ci, t in enumerate(row):
        out[ri * (h + sep): ri * (h + sep) + t.shape[0], ci * (w + sep): ci * (w + sep) + t.shape[1]] = t
(HERE / "img").mkdir(exist_ok=True)
write_png(HERE / "img" / f"{name}.png", out)
print(f"wrote img/{name}.png {out.shape}")
