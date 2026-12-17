"""Camera while Mario stands at the pipe-4 base (x >= 890, on the ground), per visit, calls 0-3: how far left can the
camera be during a wait? (unit 10 misfires in the camera-offset scan need the camera at <= ~771, Mario at screen x >= 127)
Also the same for all rows with x in 860-899 (walk-back area).
Usage: python work/analysis/critic/c26_base_camera.py"""
import numpy as np

from crlib import load

allc = []
for c in (0, 1, 2, 3):
    d = load(c)
    m = (d["x_before"] >= 890) & (d["x_before"] < 900) & d["on_ground"].astype(bool)
    for ep in np.unique(d["episode"][m]):
        mm = m & (d["episode"] == ep)
        cams = d["camera_x"][mm]
        allc += list(cams)
        print(f"c{c} ep{ep:2d}: base rows {mm.sum():3d} camera {cams.min()}..{cams.max()} (screen x "
              f"{d['mario_screen_x'][mm].min()}..{d['mario_screen_x'][mm].max()}) pre139 max {d['pre2'][mm, 139].max():6.2f}")
allc = np.array(allc)
print(f"\nall base rows: {len(allc)}; camera min {allc.min()}, q01 {np.quantile(allc, .01):.0f}, q05 "
      f"{np.quantile(allc, .05):.0f}, median {np.median(allc):.0f}; rows with camera <= 771: {(allc <= 771).sum()}")
