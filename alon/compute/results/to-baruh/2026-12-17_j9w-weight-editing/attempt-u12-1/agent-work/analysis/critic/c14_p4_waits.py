"""Every recorded visit of the pipe-4 base (x 880-899, calls 0-3): camera during the visit, Mario's screen x, and the
max of pre139 / unit-10 activation over the visit. Tests whether far-left cameras (<= 772) occur at the base and whether
unit 139 really fires there (the camera-offset scan predicts pre139 13-20 at cameras 768-771 for some waits).
Usage: python work/analysis/critic/c14_p4_waits.py"""
import numpy as np

from crlib import load

for c in (0, 1, 2, 3):
    d = load(c)
    m = (d["x_before"] >= 880) & (d["x_before"] < 900)
    for ep in np.unique(d["episode"][m]):
        mm = m & (d["episode"] == ep)
        cams = d["camera_x"][mm]
        p = d["pre2"][mm, 139]
        sx = d["mario_screen_x"][mm]
        print(f"c{c} ep{ep:2d}: rows {mm.sum():4d} camera {cams.min()}..{cams.max()} screen x {sx.min()}..{sx.max()} "
              f"pre139 max {p.max():6.2f} (rows > 12: {(p > 12).sum()})")
