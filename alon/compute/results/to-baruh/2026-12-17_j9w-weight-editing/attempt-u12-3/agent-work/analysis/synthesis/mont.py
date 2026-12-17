"""Labeled montages of recorded pictures for the synthesis (writes into this folder).
usage: python mont.py OUT.png COLS EP:FROM:TO [EP:FROM:TO ...]
Header per tile: E<ep> P<pos> X<x>, then action (* = random), Q<Qmax>, phase (G/U/D) and an E2 marker if E2 changes it."""
import sys
from pathlib import Path

import numpy as np
from syn_common import load, NAMES
from font import draw_text

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from png import save_png, upscale, montage  # noqa: E402

SHORT = {"noop": "NO", "R": "R", "R+A": "RA", "R+B": "RB", "R+A+B": "RAB", "A": "A", "L": "L", "L+A": "LA",
         "L+B": "LB", "L+A+B": "LAB", "down": "DN", "up": "UP"}
d = load()
out, cols = sys.argv[1], int(sys.argv[2])
tiles = []
K = 3
for spec in sys.argv[3:]:
    e, a, b = map(int, spec.split(":"))
    rr = np.flatnonzero(d["ep"] == e)
    for p in range(a, min(b, len(rr) - 1) + 1):
        r = rr[p]
        pic = upscale(d["t"]["picture"][r], K)
        img = np.zeros((pic.shape[0] + 26, pic.shape[1], 3), np.uint8)
        img[26:] = pic[..., None]
        a_ = NAMES[d["act"][r]]
        col = (255, 120, 120) if a_.startswith("L") else (140, 255, 140)
        draw_text(img, f"E{e} P{p} X{d['x'][r]}", 1, 2, (255, 255, 255), k=2)
        draw_text(img, f"{SHORT[a_]}{'*' if d['rnd'][r] else ''} Q{d['qrec'][r].max():.0f} {'GUDA?'[d['phase'][r]]}", 13, 2, col, k=2)
        tiles.append(img)
save_png(Path(__file__).resolve().parent / out, montage(tiles, cols))
print("saved", out, len(tiles), "tiles")
