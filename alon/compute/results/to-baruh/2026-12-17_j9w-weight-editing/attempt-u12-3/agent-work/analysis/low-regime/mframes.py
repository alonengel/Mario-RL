"""Montage of one episode's pictures (copy of work/scripts/frames.py writing into this folder).

python mframes.py EP FROM TO [STEP] [--scale K] [--cols C] --out NAME.png
"""
import sys

import numpy as np

from lr_common import HERE, NAMES, basic

sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from png import montage, save_png, upscale  # noqa: E402


def main():
    argv = sys.argv[1:]
    opts = {"--out": None, "--scale": "3", "--cols": "6"}
    for k in list(opts):
        if k in argv:
            i = argv.index(k)
            opts[k] = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
    e, a0, a1 = int(argv[0]), int(argv[1]), int(argv[2])
    step = int(argv[3]) if len(argv) > 3 else 1
    d = basic()
    t = d["t"]
    rows = np.flatnonzero(d["ep"] == e)
    sel = rows[a0:min(a1, len(rows)):step]
    imgs = []
    for i, r in enumerate(sel):
        imgs.append(upscale(t["picture"][r], int(opts["--scale"])))
        q = d["q"][r]
        top = np.argsort(-q)[:3]
        print(f"[{i:2d}] pos {d['pos'][r]:4d} x {d['x'][r]:4d} act {NAMES[d['act'][r]]:6s}{'(rnd)' if d['rnd'][r] else '     '} "
              + " ".join(f"{NAMES[j]}={q[j]:.2f}" for j in top))
    out = HERE / "img" / (opts["--out"] or f"e{e}_{a0}_{a1}.png")
    out.parent.mkdir(exist_ok=True)
    save_png(out, montage(imgs, cols=int(opts["--cols"])))
    print("saved", out)


if __name__ == "__main__":
    main()
