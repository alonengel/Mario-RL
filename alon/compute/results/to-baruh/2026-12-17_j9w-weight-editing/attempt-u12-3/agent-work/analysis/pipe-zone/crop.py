"""Labeled montage of a crop of one episode's pictures (zoomed).
python work/analysis/pipe-zone/crop.py EP FROM TO [STEP] [--rows R0:R1] [--colsrange C0:C1] [--scale K] [--cols C]
    [--pos p1,p2,...] --out NAME.png
"""
import sys

import numpy as np

from mont import big_text
from pz import HAS_A, HAS_L, HAS_R, HERE, SHORT, load_trace, montage, save_png, upscale


def tile(t, rows, p, scale, r0, r1, c0, c1):
    i = rows[p]
    pic = upscale(t["picture"][i][r0:r1, c0:c1], scale)
    h, w = pic.shape
    band = 30
    out = np.zeros((h + band, max(w, 120), 3), np.uint8)
    out[band:, :w, :] = pic[:, :, None]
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
    opts = {"--scale": "4", "--cols": "8", "--out": None, "--rows": "30:84", "--colsrange": "0:84", "--pos": None}
    for k in list(opts):
        if k in argv:
            i = argv.index(k)
            opts[k] = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
    e = int(argv[0])
    t, _ = load_trace(0)
    rows = np.flatnonzero(t["episode"] == e)
    if opts["--pos"]:
        ps = [int(v) for v in opts["--pos"].split(",")]
    else:
        a0, a1 = int(argv[1]), int(argv[2])
        step = int(argv[3]) if len(argv) > 3 else 1
        ps = list(range(a0, min(a1, len(rows)), step))
    r0, r1 = map(int, opts["--rows"].split(":"))
    c0, c1 = map(int, opts["--colsrange"].split(":"))
    imgs = [tile(t, rows, p, int(opts["--scale"]), r0, r1, c0, c1) for p in ps]
    out = opts["--out"] or f"crop_e{e}.png"
    path = HERE / "img" / out
    path.parent.mkdir(exist_ok=True)
    save_png(path, montage(imgs, cols=int(opts["--cols"])))
    print("saved", path, len(ps), "tiles")


if __name__ == "__main__":
    main()
