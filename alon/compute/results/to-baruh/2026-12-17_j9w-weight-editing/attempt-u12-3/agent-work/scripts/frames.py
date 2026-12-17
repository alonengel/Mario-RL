"""Dump pictures of one episode as a PNG montage (upscaled), with a text legend.

python frames.py CALL EPISODE FROM TO [STEP] [--out NAME]
FROM/TO are row positions inside the episode (negative = from the end). STEP = take every STEP-th decision.
"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace
from png import montage, save_png, upscale


def main():
    argv = sys.argv[1:]
    out = None
    if "--out" in argv:
        i = argv.index("--out")
        out = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if "--scale" in argv:
        i = argv.index("--scale")
        argv = argv[:i] + argv[i + 2:]
    cols = 6
    if "--cols" in argv:
        i = argv.index("--cols")
        cols = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    args = argv
    call, e, a0, a1 = int(args[0]), int(args[1]), int(args[2]), int(args[3])
    step = int(args[4]) if len(args) > 4 else 1
    out = out or f"c{call}_e{e}_{a0}_{a1}.png"
    t, res = load_trace(call)
    rows = np.flatnonzero(t["episode"] == e)
    n = len(rows)
    if a1 == 0 and a0 < 0:
        a1 = n
    a0 = a0 + n if a0 < 0 else a0
    a1 = a1 + n if a1 < 0 else min(a1, n)
    sel = rows[a0:a1:step]
    scale = int(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 3
    imgs = []
    for i, r in enumerate(sel):
        im = upscale(t["picture"][r], scale)
        imgs.append(im)
        q = t["q"][r]
        top = np.argsort(-q)[:3]
        print(f"[{i:2d}] pos {r - rows[0]:4d} x {t['x_before'][r]:4d} act {NAMES[t['action'][r]]:6s}"
              f"{'(rnd)' if t['random'][r] else '     '} " + " ".join(f"{NAMES[j]}={q[j]:.3f}" for j in top))
    path = ROOT / "work" / "img" / out
    path.parent.mkdir(exist_ok=True)
    save_png(path, montage(imgs, cols=cols))
    print("saved", path)


if __name__ == "__main__":
    main()
