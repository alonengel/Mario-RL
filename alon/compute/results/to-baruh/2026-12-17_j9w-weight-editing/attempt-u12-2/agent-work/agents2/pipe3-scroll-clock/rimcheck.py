"""Print dark-rim runs on picture rows 54-56 (4-tile pipe rims) for some decisions, to check the camera estimate."""
import sys

import numpy as np

from common import ME, load_call, _runs, COLPX

c, e, s0, s1 = (int(v) for v in sys.argv[1:5])
d = load_call(c, feat=False)
T = np.load(ME / f"table_{c:03d}.npz")
m = np.flatnonzero((d["episode"] == e) & (d["step"] >= s0) & (d["step"] <= s1))
for i in m:
    p = d["picture"][i].astype(np.int16)
    runs = {r: [(c0, ln) for (c0, ln) in _runs(p[r]) if ln >= 6] for r in (54, 55, 56)}
    lip = [c0 for (c0, ln) in runs[55] if 8 <= ln <= 12]
    cams = [736 - (c0 - 1) * COLPX for c0 in lip]
    print(f"step {d['step'][i]} x {d['x_before'][i]} cam_est {T['cam'][i]:.0f} rim runs r55 {runs[55]} "
          f"-> cam if pipe3: {[round(v) for v in cams]}")
