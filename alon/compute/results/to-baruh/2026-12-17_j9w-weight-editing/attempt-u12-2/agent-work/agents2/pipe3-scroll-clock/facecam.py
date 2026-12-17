"""Camera offset at pipe faces: per arrival (unique), the camera when static, the pipe's picture column, the speed
before arrival, and S3/z349 when static."""
import hashlib

import numpy as np

from common import ME, COLPX, load_call

PIPE_X = {3: 736, 4: 912}
seen = set()
rows_out = []
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k = g["face"], g["k"]
    ep, st, x = d["episode"], d["step"], d["x_before"]
    for i in np.flatnonzero(((face == 3) | (face == 4)) & (k == 0)):
        key = hashlib.md5(d["picture"][i].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        rows = np.flatnonzero(ep == ep[i])
        j = np.searchsorted(rows, i)
        speed = x[rows[j]] - x[rows[max(0, j - 2)]]
        # first static decision of this stretch
        stat = [rows[q] for q in range(j, len(rows)) if face[rows[q]] == face[i] and T["scroll"][rows[q]] == 0
                and T["height"][rows[q]] < 6]
        if stat:
            r = stat[0]
            col = (PIPE_X[face[i]] - T["cam"][r]) / COLPX
            rows_out.append((c, ep[i], face[i], st[i], speed, T["cam"][r], col, T["S3"][r], T["zc"][r, 349]))
for r in sorted(rows_out, key=lambda v: (v[2], v[6])):
    print(f"c{r[0]} e{r[1]:2d} pipe {r[2]} arrival step {r[3]:3d} speed(2 dec) {r[4]:3d}  static cam {r[5]:5.0f} "
          f"pipe col {r[6]:5.1f}  S3 {r[7]:5.1f}  z349 {r[8]:5.1f}")
