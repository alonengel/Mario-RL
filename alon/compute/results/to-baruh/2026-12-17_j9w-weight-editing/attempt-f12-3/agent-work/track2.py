"""Rough height of Mario while the screen scrolls: he sits in picture columns ~35-43.
In those columns, rows 30..71, find the topmost pixel that is neither sky (137 +- 10) nor bright (> 180).
Pipes, bushes and enemies in the same columns disturb it; read the numbers with the action log.
track2.py CALL EP X0 X1"""
import sys
import numpy as np
from lib import load_call, episodes, ACT

call, ep, x0, x1 = (int(v) for v in sys.argv[1:5])
tr, res = load_call(call)
sl = dict(episodes(tr))[ep]
pic = tr["picture"][sl].astype(int)
x, a, rnd = tr["x_before"][sl].astype(int), tr["action"][sl], tr["random"][sl]
out = []
for i in np.flatnonzero((x >= x0) & (x <= x1)):
    band = pic[i][30:72, 35:44]
    odd = (np.abs(band - 137) > 10) & (band < 181)
    rows = np.flatnonzero(odd.any(1))
    top = int(rows.min()) + 30 if len(rows) else -1
    # height in screen pixels of that top row above the standing position (top row 66 when standing)
    out.append(f"{x[i]}:{ACT[a[i]]}{'*' if rnd[i] else ''}:r{top}")
print(f"ep {ep} (max_x {res['episodes'][ep]['max_x']}): " + " ".join(out))
