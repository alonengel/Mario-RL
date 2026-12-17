"""Labelled montages of recorded call-001/000 pictures (writes PNGs into this folder).
usage: python -B mont2.py OUT.png COLS CALL EDIT EP:POSFROM:POSTO [EP:POSFROM:POSTO ...]
EDIT = a candidate name from s3_eval.E, or 'none'. Header line 1: E<ep> P<pos> X<x> <phase>; line 2: try1 action
(* = random row, played action shown) -> edit argmax if different (yellow), Qmax. A red tick marks Mario's feet row
(locator) at his screen column."""
import sys

import numpy as np
from syn2 import HERE, ROOT, HAS_A, SHORT, load, apply
from font import draw_text

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import save_png, upscale, montage  # noqa: E402

out, cols, call, edit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
d = load(call)
t = d["t"]
if edit != "none":
    from s3_eval import E
    W9, b9 = apply(E[edit])
    an = (d["h"] @ W9.T + b9).argmax(1)
else:
    an = d["a_ref"]
K = 3
tiles = []
for spec in sys.argv[5:]:
    e, a, b = map(int, spec.split(":"))
    for p in range(a, b + 1):
        js = np.flatnonzero((d["ep"] == e) & (d["pos"] == p))
        if len(js) == 0:
            continue
        j = js[0]
        r = d["rows"][j]
        pic = upscale(t["picture"][r], K)
        img = np.zeros((pic.shape[0] + 26, pic.shape[1], 3), np.uint8)
        img[26:] = pic[..., None]
        col = int(round(d["m"][j] * 84 / 256)) * K if d["m"][j] > 0 else 2
        fy = int(d["feet"][j]) * K + 26
        if 26 <= fy < img.shape[0]:
            img[fy:fy + 2, max(col - 6, 0):col + 6] = (255, 0, 0)
        played = d["act"][j]
        txt1 = f"E{e} P{p} X{d['x'][j]} {'GUDA?'[d['ph'][j]]}"
        txt2 = f"{SHORT[played]}{'*' if d['rnd'][j] else ''}"
        colr = (140, 255, 140) if not HAS_A[played] else (255, 160, 255)
        if an[j] != d["a_ref"][j]:
            txt2 += f">{SHORT[an[j]]}"
            colr = (255, 255, 0)
        txt2 += f" Q{d['qmax'][j]:.0f}"
        draw_text(img, txt1, 1, 2, (255, 255, 255), k=2)
        draw_text(img, txt2, 13, 2, colr, k=2)
        tiles.append(img)
save_png(HERE / out, montage(tiles, cols))
print("saved", out, len(tiles), "tiles")
