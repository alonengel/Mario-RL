"""Labeled montage of one episode's pictures.
python work/analysis/pipe-zone/mont.py EP FROM TO [STEP] [--scale K] [--cols C] --out NAME.png
Each tile: picture (upscaled) + band: 'P<pos> X<x>' and '<action>[*] Q<qmax>'.
Action text colour: green = right-family, red = left-family, white = other.
Square after the action: cyan = fresh A press (previous decision had no A), magenta = A still held, none = no A.
"""
import sys

import numpy as np

from pz import HAS_A, HAS_L, HAS_R, HERE, SHORT, load_trace, montage, save_png, upscale

_FONT = __import__("pz")._F


def big_text(img, text, y, x, col, s=2):
    for k, ch in enumerate(text):
        bits = _FONT.get(ch.upper(), _FONT[" "])
        for i in range(5):
            for j in range(3):
                if bits[i * 3 + j] == "1":
                    yy, xx = y + i * s, x + (4 * k + j) * s
                    img[yy:yy + s, xx:xx + s] = col


def tile(t, rows, p, scale):
    i = rows[p]
    pic = upscale(t["picture"][i], scale)
    h, w = pic.shape
    band = 30
    out = np.zeros((h + band, w, 3), np.uint8)
    out[band:, :, :] = pic[:, :, None]
    out[:band] = 30
    a = int(t["action"][i])
    big_text(out, f"P{p} X{int(t['x_before'][i])}", 2, 2, (255, 255, 255))
    col = (90, 230, 90) if HAS_R[a] else (255, 80, 80) if HAS_L[a] else (255, 255, 255)
    txt = SHORT[a] + ("*" if t["random"][i] else "")
    big_text(out, txt, 16, 2, col)
    big_text(out, f"Q{int(round(float(t['q'][i].max())))}", 16, 2 + 8 * (len(txt) + 1) + 12, (230, 230, 120))
    if HAS_A[a]:
        fresh = p == 0 or not HAS_A[int(t["action"][rows[p - 1]])]
        c = (0, 230, 230) if fresh else (230, 0, 230)
        x0 = 2 + 8 * len(txt) + 2
        out[16:26, x0:x0 + 8] = c
    return out


def main():
    argv = sys.argv[1:]
    opts = {"--scale": "3", "--cols": "6", "--out": None}
    for k in list(opts):
        if k in argv:
            i = argv.index(k)
            opts[k] = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
    e, a0, a1 = int(argv[0]), int(argv[1]), int(argv[2])
    step = int(argv[3]) if len(argv) > 3 else 1
    t, _ = load_trace(0)
    rows = np.flatnonzero(t["episode"] == e)
    a1 = min(a1, len(rows))
    ps = list(range(a0, a1, step))
    imgs = [tile(t, rows, p, int(opts["--scale"])) for p in ps]
    out = opts["--out"] or f"e{e}_{a0}_{a1}.png"
    path = HERE / "img" / out
    path.parent.mkdir(exist_ok=True)
    save_png(path, montage(imgs, cols=int(opts["--cols"])))
    print("saved", path, len(ps), "tiles")


if __name__ == "__main__":
    main()
