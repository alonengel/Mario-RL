"""Gap 3-4 landings with the Goomba distance: for every game of a call that descends from pipe 3, the first ground row
at x >= 770: landing x, A held before, the try3-without-E122 action at the last airborne decision (call 4: what would have
been without the vote), the Goomba centre distances (pairs/goomba.py detector, works in front of the hill), and the
outcome (passed pipe 4 = max x >= 944).
Usage: python work/analysis/critic2/k26_gap34_dc.py CALL"""
import sys

import numpy as np

from k00_lib import load, SH, HA, ROOT

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402

call = int(sys.argv[1])
d = load(call)
tr = d["tr"]
z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
h = np.maximum(d["pre3"].astype(np.float64), 0)
q3 = d["Q_try3"].astype(np.float64)
qm = q3.copy()
qm[:, 5] -= 0.6 * h[:, 122]
gm = qm.argmax(1)
key = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(d["episode"], d["step"]))}
for ep in range(30):
    m = np.flatnonzero(d["episode"] == ep)
    if not len(m) or d["ep_max"][m[0]] < 770:
        continue
    x = d["x_before"][m]
    k770 = np.flatnonzero(x >= 770)
    if not len(k770):
        continue
    land = next((k for k in range(k770[0], len(m)) if d["on_ground"][m[k]] and d["mario_row_bottom"][m[k]] >= 69), None)
    if land is None:
        continue
    i = m[land]
    j = key.get((ep, int(d["step"][i]) - 1))
    r = d["rows"][i]
    gs = goombas(tr["picture"][r], int(z["camera_x"][r]), z["mario_col_pred"][r])
    dcs = [cx - d["x_before"][i] - 8 for cx, nb, nd in gs if cx - d["x_before"][i] - 8 > -24]
    prev = f"{SH[d['action'][j]]} (without E122 {SH[gm[j]]})" if j is not None else "?"
    out = "PASS" if d["ep_max"][i] >= 944 else f"DIED {d['ep_max'][i]}"
    print(f"e{ep:2d} landing s{d['step'][i]} x{d['x_before'][i]} Aheld {d['a_held_prev'][i]} last airborne {prev}; "
          f"Goombas dc {' '.join(f'{v:+.0f}' for v in dcs) or '-'}; {out}")
