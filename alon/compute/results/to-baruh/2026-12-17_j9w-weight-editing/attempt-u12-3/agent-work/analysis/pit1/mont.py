"""Labelled montages of the pit approach. Writes into work/analysis/pit1/.
usage: python work/analysis/pit1/mont.py OUT.png COLS CALL:EP:XFROM:XTO [CALL:EP:XFROM:XTO ...] [--full]
Tiles: picture crop (cols 22-73, rows 38-83; --full = whole picture) upscaled x4, header 'C<call> E<ep> P<pos> X<x>',
second line action (* = random) Q<Qmax> phase (G ground, U up, D down, P pit) and 'P' if A is pressed fresh.
A red tick marks the locator's feet row at Mario's column; a yellow line marks the pit edges (level x 1104 / 1136)."""
import sys

import numpy as np

from font import draw_text
from pitcommon import HAS_A, HERE, NAMES, SHORT, load_call
from png import montage, save_png, upscale

PX = 256 / 84.0
args = [a for a in sys.argv[1:] if not a.startswith("--")]
full = "--full" in sys.argv
out, cols = args[0], int(args[1])
cache = {}
tiles = []
K = 4
for spec in args[2:]:
    call, e, x0, x1 = map(int, spec.split(":"))
    if call not in cache:
        cache[call] = load_call(call)
    d = cache[call]
    rr = np.flatnonzero(d["ep"] == e)
    for p, r in enumerate(rr):
        if not (x0 <= d["x"][r] <= x1) or np.isnan(d["y"][r]):
            continue
        pic = d["t"]["picture"][r].astype(np.uint8)
        rgb = np.repeat(pic[..., None], 3, axis=2).copy()
        S = d["x"][r] - d["m"][r]
        for edge in (1104, 1136):
            c = int(round((edge - S + 0.5) / PX - 0.5))
            if 0 <= c < 84:
                rgb[70:84, c] = (230, 200, 0)
        cm = int(round((d["m"][r] + 8) / PX))
        fy = int(d["y"][r])
        if 0 <= fy < 84:
            for cc in (cm - 4, cm + 4):
                if 0 <= cc < 84:
                    rgb[fy, cc] = (255, 0, 0)
        if not full:
            rgb = rgb[38:84, 22:74]
        img_p = upscale(rgb, K)
        img = np.zeros((img_p.shape[0] + 26, img_p.shape[1], 3), np.uint8)
        img[26:] = img_p
        a = d["act"][r]
        nm = NAMES[a]
        col = (255, 120, 120) if nm.startswith("L") else ((140, 255, 140) if HAS_A[a] else (150, 200, 255))
        press = HAS_A[a] and not d["prevA"][r]
        draw_text(img, f"C{call} E{e} P{p} X{d['x'][r]}", 1, 2, (255, 255, 255), k=2)
        draw_text(img, f"{SHORT[nm]}{'*' if d['rnd'][r] else ''} Q{d['q'][r].max():.0f} {d['phase'][r]}{' P' if press else ''}",
                  13, 2, col, k=2)
        tiles.append(img)
save_png(HERE / out, montage(tiles, cols))
print("saved", out, len(tiles), "tiles")
