"""Debug: picture | background | |residual| (x3) | unstable mask for given trace rows of a call.
Usage: python work/analysis/late/l05c_resid.py CALL EP STEP [STEP ...]"""
import sys
import numpy as np
from latelib import late_panorama, load, write_png, montage, HERE, R0

call, e = int(sys.argv[1]), int(sys.argv[2])
steps = [int(s) for s in sys.argv[3:]]
res, tr, z = load(call)
pano = late_panorama()
tiles = []
for s in steps:
    i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
    c = int(z["camera_x"][i])
    bg, exact, unst = pano.background(c)
    p = tr["picture"][i, R0:].astype(np.float64)
    d = np.abs(p - bg)
    tiles += [p, bg, np.clip(d * 3, 0, 255), unst * 255.0, exact * 255.0]
    print(f"step {s} cam {c} exact {exact.mean():.2f} unst {unst.sum()} max|d| {d.max():.0f} n(|d|>22) {(d > 22).sum()}")
write_png(HERE / "img" / f"resid_c{call}e{e}.png", montage([np.clip(t, 0, 255).astype(np.uint8) for t in tiles], cols=5, scale=3))
