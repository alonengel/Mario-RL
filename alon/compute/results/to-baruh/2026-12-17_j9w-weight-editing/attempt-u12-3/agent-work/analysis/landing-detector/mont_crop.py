"""Cropped, enlarged montage around Mario's scroll column (picture rows R0..83, cols C0..C1), one tile per decision.
usage: python mont_crop.py OUT.png COLS EP:FROM:TO [EP:FROM:TO ...]
Each tile = the newest picture of the decision; label: P<pos> X<x>, action (* random), phase letter (G U D,
L = LAND row, F = first ground row), feet row. Grid lines at conv cell origins (every 8 picture px)."""
import sys
from pathlib import Path

import numpy as np
from ld_common import load, NAMES
from font import draw_text

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from png import save_png, upscale, montage  # noqa: E402

SHORT = {"noop": "NO", "R": "R", "R+A": "RA", "R+B": "RB", "R+A+B": "RAB", "A": "A", "L": "L", "L+A": "LA",
         "L+B": "LB", "L+A+B": "LAB", "down": "DN", "up": "UP"}
K = 5
R0, C0, C1 = 24, 16, 72


def tile(d, r_full):
    t = d["t"]
    pic = t["picture"][r_full][R0:84, C0:C1]
    pic = upscale(pic, K)
    img = np.zeros((pic.shape[0] + 26, pic.shape[1], 3), np.uint8)
    img[26:] = pic[..., None]
    for g in range(0, 84, 8):
        if g >= R0:
            yy = 26 + (g - R0) * K
            img[yy, :, 2] = 255
        if C0 <= g < C1:
            xx = (g - C0) * K
            img[26:, xx, 2] = 255
    f = d["feet_full"][r_full]
    if R0 <= f < 84:
        y = 26 + int(f - R0) * K + K - 1
        img[y:y + 2, :8] = (255, 0, 0)
    ep = t["episode"][r_full]
    rows = np.flatnonzero(t["episode"] == ep)
    pos = r_full - rows[0]
    a_ = NAMES[t["action"][r_full]]
    col = (255, 120, 120) if a_.startswith("L") else (140, 255, 140)
    i = d["inv"][r_full]
    if i >= 0:
        letter = "L" if d["land"][i] else ("F" if d["fg"][i] else "GUDA?"[d["ph"][i]])
    else:
        letter = "GUDA?"[d["ph_full"][r_full]]
    draw_text(img, f"E{ep} P{pos} X{t['x_before'][r_full]}", 1, 2, (255, 255, 255), k=2)
    draw_text(img, f"{SHORT[a_]}{'*' if t['random'][r_full] else ''} {letter} F{f:.0f} Q{t['q'][r_full].max():.0f}",
              13, 2, col, k=2)
    return img


def main():
    args = sys.argv[1:]
    call = 0
    if "--call" in args:
        i = args.index("--call")
        call = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    out, cols = args[0], int(args[1])
    d = load(features=False, hidden=False, call=call)
    t = d["t"]
    tiles = []
    for spec in args[2:]:
        e, a, b = map(int, spec.split(":"))
        rr = np.flatnonzero(t["episode"] == e)
        for p in range(a, min(b, len(rr) - 1) + 1):
            tiles.append(tile(d, rr[p]))
    save_png(HERE / out, montage(tiles, cols))
    print("saved", out, len(tiles))


if __name__ == "__main__":
    main()
