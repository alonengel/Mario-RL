"""Labelled montages for the landing-detector analysis (writes PNGs into this folder).
usage: python mont.py OUT.png MODE SPEC [SPEC ...]
  MODE 'seq'   : SPEC = EP:FROM:TO  -> one tile per decision (newest picture), 8 tiles per line
  MODE 'stack' : SPEC = EP:POS      -> one line per decision with its 4 stacked pictures (oldest..newest)
Tile header: E<ep> P<pos> X<x>; second line: action (* random), Qmax, phase letter (G U D L=land F=first ground),
feet row. Grid lines every 8 picture px (conv cell origins) are drawn faintly; the red tick marks the feet row."""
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
K = 3


def tile(d, r_full, label2=True, extra=""):
    t = d["t"]
    pic = upscale(t["picture"][r_full], K)
    img = np.zeros((pic.shape[0] + 26, pic.shape[1], 3), np.uint8)
    img[26:] = pic[..., None]
    for g in range(0, 84, 8):  # faint grid at conv-cell origins
        img[26 + g * K, :, 2] = np.minimum(255, img[26 + g * K, :, 2].astype(int) + 60)
        img[26:, g * K, 2] = np.minimum(255, img[26:, g * K, 2].astype(int) + 60)
    f = d["feet_full"][r_full]
    if 0 <= f < 84:
        y = 26 + int(f) * K
        img[y:y + 2, :6] = (255, 0, 0)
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
    if label2:
        draw_text(img, f"{SHORT[a_]}{'*' if t['random'][r_full] else ''} Q{t['q'][r_full].max():.0f} {letter} F{f:.0f}{extra}",
                  13, 2, col, k=2)
    return img


def main():
    out, mode = sys.argv[1], sys.argv[2]
    d = load(features=False, hidden=False)
    t = d["t"]
    tiles = []
    cols = 8
    if mode == "seq":
        for spec in sys.argv[3:]:
            e, a, b = map(int, spec.split(":"))
            rr = np.flatnonzero(t["episode"] == e)
            for p in range(a, min(b, len(rr) - 1) + 1):
                tiles.append(tile(d, rr[p]))
    else:
        cols = 4
        for spec in sys.argv[3:]:
            e, p = map(int, spec.split(":"))
            rr = np.flatnonzero(t["episode"] == e)
            for k in range(4):
                tiles.append(tile(d, rr[p - 3 + k], label2=(k == 3) or True))
    save_png(HERE / out, montage(tiles, cols))
    print("saved", out, len(tiles))


if __name__ == "__main__":
    main()
