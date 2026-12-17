"""Labelled montages of recorded pictures (writes into this folder).
usage: python mont.py OUT.png COLS CALL EP:FROM:TO [EP:FROM:TO ...] [--rows R0:R1] [--k K] [--nobox]
FROM/TO = positions in the episode (negative = from the end; TO 0 = last).
Header per tile: line 1 E<ep> P<pos> X<x>; line 2 action (* = random) Q<Qmax>, H if A was held by the previous action,
phase letter (G ground, U up, D down, A apex, ? unsure; from loc_CCC.npz); line 3 runner-up action and its gap.
Green = right-moving action, red = left, white = other. A red box marks the locator's Mario estimate (band from
x_before - scroll, feet/top rows), unless --nobox."""
import sys

import numpy as np

from lz_common import HERE, HAS_A, SHORT, load_trace, ep_rows
from font import draw_text

sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from png import save_png, upscale, montage  # noqa: E402

argv = sys.argv[1:]
K = 3
R0, R1 = 0, 84
box = True
if "--k" in argv:
    i = argv.index("--k"); K = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
if "--rows" in argv:
    i = argv.index("--rows"); R0, R1 = map(int, argv[i + 1].split(":")); argv = argv[:i] + argv[i + 2:]
if "--nobox" in argv:
    argv.remove("--nobox"); box = False
out, cols, call = argv[0], int(argv[1]), int(argv[2])
t, _ = load_trace(call)
try:
    loc = np.load(HERE / f"loc_{call:03d}.npz")
except FileNotFoundError:
    loc = None
PX = 256 / 84.0
HDR = 38
tiles = []
for spec in argv[3:]:
    e, a, b = map(int, spec.split(":"))
    rr = ep_rows(t, e)
    n = len(rr)
    a = a + n if a < 0 else a
    b = b + n - 1 if b <= 0 else min(b, n - 1)
    for p in range(a, b + 1):
        r = rr[p]
        pic = np.repeat(t["picture"][r][R0:R1, :, None], 3, axis=2).astype(np.uint8).copy()
        ph = "?"
        if loc is not None:
            ph = "GUDA?"[int(loc["phase"][r])]
            if box:
                mm = loc["m"][r]
                c0 = int(np.clip(np.floor((mm - 1) / PX), 0, 83))
                c1 = int(np.clip(np.ceil((mm + 16) / PX), 0, 83))
                y1 = int(np.clip(loc["y"][r] + 1, 0, 83)) - R0
                y0 = int(np.clip(loc["top"][r] - 1, 0, 83)) - R0
                red = np.array([255, 0, 0], np.uint8)
                for yy in (y0, y1):
                    if 0 <= yy < pic.shape[0]:
                        pic[yy, c0:c1 + 1] = red
                for cc in (c0, c1):
                    pic[max(y0, 0):max(min(y1 + 1, pic.shape[0]), 0), cc] = red
        pic = upscale(pic, K)
        img = np.zeros((pic.shape[0] + HDR, pic.shape[1], 3), np.uint8)
        img[HDR:] = pic
        act = int(t["action"][r])
        held = p > 0 and HAS_A[t["action"][rr[p - 1]]]
        q = t["q"][r]
        o = np.argsort(-q)
        col = (255, 120, 120) if SHORT[act].startswith("L") else ((140, 255, 140) if SHORT[act].startswith("R") else (255, 255, 255))
        draw_text(img, f"E{e} P{p} X{t['x_before'][r]}", 1, 2, (255, 255, 255), k=2)
        draw_text(img, f"{SHORT[act]}{'*' if t['random'][r] else ''} Q{q.max():.0f}{' H' if held else ''} {ph}", 13, 2, col, k=2)
        draw_text(img, f"2:{SHORT[o[1]]} -{q[o[0]] - q[o[1]]:.2f}", 25, 2, (200, 200, 255), k=2)
        tiles.append(img)
save_png(HERE / out, montage(tiles, cols))
print("saved", out, len(tiles), "tiles")
