"""Render the 4-picture observation (oldest -> newest, one montage row per decision) of selected decisions, cropped,
to work/analysis/g1/img/NAME.png. Prints pre139 for each row.
Usage: python work/analysis/g1/g27_stacks.py CALL NAME R0 R1 C0 C1 EP:STEP [EP:STEP ...] [--scale 4]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data  # noqa: E402
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import obs_for, write_png, montage  # noqa: E402

args = sys.argv[1:]
scale = 4
if "--scale" in args:
    k = args.index("--scale"); scale = int(args[k + 1]); args = args[:k] + args[k + 2:]
call, name = int(args[0]), args[1]
r0, r1, c0, c1 = (int(v) for v in args[2:6])
d = load_call_data(call)
imgs = []
for spec in args[6:]:
    e, s = (int(v) for v in spec.split(":"))
    k = np.flatnonzero((d["episode"] == e) & (d["step"] == s))[0]
    ob = obs_for(d["tr"], d["rows"][[k]])[0]
    imgs += [ob[j][r0:r1, c0:c1] for j in range(4)]
    print(f"ep {e} s {s} x {d['x_before'][k]}: pre139 {d['pre'][k, 139]:.2f}")
write_png(HERE / "img" / f"{name}.png", montage(imgs, cols=4, scale=scale))
print("wrote", HERE / "img" / f"{name}.png")
