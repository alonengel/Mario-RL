"""Cropped, upscaled montage of an episode's pictures.

python crops.py EP FROM TO [STEP] [--y Y0:Y1] [--xc X0:X1] [--scale K] [--cols C] --out NAME.png
Also prints per-decision x, action, Qmax and the mean abs difference to the picture 3 decisions earlier.
"""
import sys

import numpy as np

from lr_common import HERE, NAMES, basic

sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from png import montage, save_png, upscale  # noqa: E402


def main():
    argv = sys.argv[1:]
    opts = {"--out": None, "--scale": "5", "--cols": "6", "--y": "24:84", "--xc": "0:84"}
    for k in list(opts):
        if k in argv:
            i = argv.index(k)
            opts[k] = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
    e, a0, a1 = int(argv[0]), int(argv[1]), int(argv[2])
    step = int(argv[3]) if len(argv) > 3 else 1
    y0, y1 = map(int, opts["--y"].split(":"))
    x0, x1 = map(int, opts["--xc"].split(":"))
    d = basic()
    t = d["t"]
    pics = t["picture"]
    rows = np.flatnonzero(d["ep"] == e)
    sel = rows[a0:min(a1, len(rows)):step]
    imgs = []
    for i, r in enumerate(sel):
        im = pics[r, y0:y1, x0:x1].copy()
        imgs.append(upscale(im, int(opts["--scale"])))
        q = d["q"][r]
        diff3 = np.abs(pics[r].astype(int) - pics[r - 3].astype(int)).mean() if d["pos"][r] >= 3 else np.nan
        top = np.argsort(-q)[:3]
        print(f"[{i:2d}] pos {d['pos'][r]:4d} x {d['x'][r]:4d} act {NAMES[d['act'][r]]:6s}{'(rnd)' if d['rnd'][r] else '     '} "
              f"Qmax {q.max():6.2f} d3 {diff3:5.2f} | " + " ".join(f"{NAMES[j]}={q[j]:.2f}" for j in top))
    out = HERE / "img" / (opts["--out"] or f"crop_e{e}_{a0}_{a1}.png")
    out.parent.mkdir(exist_ok=True)
    save_png(out, montage(imgs, cols=int(opts["--cols"]), fill=255))
    print("saved", out)


if __name__ == "__main__":
    main()
