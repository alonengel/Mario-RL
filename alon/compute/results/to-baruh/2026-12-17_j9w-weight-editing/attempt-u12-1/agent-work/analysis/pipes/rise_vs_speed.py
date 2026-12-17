"""Jump height (rise in picture rows, 1 row = 2.86 screen px) vs run-up speed and hold length, ground take-offs.
Usage: python rise_vs_speed.py CALL
A 4-block pipe needs the feet ~22 rows (64 px) above the ground (standing row on pipes 3/4 is 49-50, ground 71-73)."""
import sys
import numpy as np
from common import HERE

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
J = dict(np.load(HERE / f"jumps_{call:03d}.npz"))
ok = (J["row0"] >= 66) & (J["apex_row"] >= 0) & (J["flight"] >= 3) & (J["xmax"] - J["x0"] > -40)
sp = np.abs(J["dxp"])
print("full-hold jumps (A held >= 8 decisions): rise by run-up speed |dx_prev| (px/decision)")
for lo, hi in ((0, 2), (2, 5), (5, 7), (7, 9), (9, 13)):
    m = ok & (J["n_hold"] >= 8) & (sp >= lo) & (sp < hi)
    if m.any():
        r = J["rise"][m]
        print(f"  speed {lo:2d}-{hi-1:2d}: n {m.sum():3d}  rise rows median {np.median(r):.0f} (min {r.min()}, max {r.max()})  "
              f"~{np.median(r)*2.86:.0f} px")
print("rise by hold length (all speeds)")
for h in (1, 2, 3, 4, 5, 6, 7, 8):
    m = ok & ((J["n_hold"] == h) if h < 8 else (J["n_hold"] >= 8))
    if m.any():
        r = J["rise"][m]
        print(f"  hold {h}{'+' if h == 8 else ' '}: n {m.sum():3d} rise rows median {np.median(r):.0f} (10-90%: {np.percentile(r,10):.0f}-{np.percentile(r,90):.0f})")
