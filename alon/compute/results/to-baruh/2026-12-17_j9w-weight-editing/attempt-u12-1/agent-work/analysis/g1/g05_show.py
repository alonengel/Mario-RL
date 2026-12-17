"""Render the newest picture of selected decisions (call, episode, step list) into one PNG montage in img/.
Usage: python work/analysis/g1/g05_show.py CALL NAME EP:STEP[,STEP...] [EP:STEP...] [--scale 3] [--cols 6]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, write_png, montage  # noqa: E402

args = sys.argv[1:]
scale, cols = 3, 6
if "--scale" in args:
    k = args.index("--scale"); scale = int(args[k + 1]); args = args[:k] + args[k + 2:]
if "--cols" in args:
    k = args.index("--cols"); cols = int(args[k + 1]); args = args[:k] + args[k + 2:]
call, name = int(args[0]), args[1]
res, tr = load_call(call)
imgs = []
for spec in args[2:]:
    e, steps = spec.split(":")
    for s in steps.split(","):
        i = np.flatnonzero((tr["episode"] == int(e)) & (tr["step"] == int(s)))
        if len(i):
            imgs.append(tr["picture"][i[0]])
            print(f"ep {e} step {s} x {tr['x_before'][i[0]]} action {tr['action'][i[0]]}")
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=cols, scale=scale))
print("wrote", HERE / "img" / f"{name}.png")
