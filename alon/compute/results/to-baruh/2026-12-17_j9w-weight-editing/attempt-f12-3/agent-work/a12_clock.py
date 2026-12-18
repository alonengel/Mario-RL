"""Look for a periodic signal in the HUD (coin icon) during a static stretch: a12 CALL EP START COUNT"""
import sys
import numpy as np
from lib import load_call, episodes, ACT

np.set_printoptions(linewidth=250)
call, ep, start, count = (int(v) for v in sys.argv[1:5])
tr, res = load_call(call)
sl = dict(episodes(tr))[ep]
pic = tr["picture"][sl].astype(int)
x, step = tr["x_before"][sl], tr["step"][sl]
seg = pic[start:start + count]
# which pixels in the top 14 rows vary over the stretch?
var = seg[:, :14, :].std(0)
ys, xs = np.nonzero(var > 3)
print("varying HUD pixels (row, col, sd, min, max):")
for r, c in zip(ys, xs):
    print(r, c, round(float(var[r, c]), 1), seg[:, r, c].min(), seg[:, r, c].max())
print("\nstep : values of the most varying HUD pixels")
order = np.argsort(-var[ys, xs])[:6]
sel = [(ys[i], xs[i]) for i in order]
print("pixels", sel)
for i in range(count):
    print(int(step[start + i]), int(x[start + i]), [int(seg[i, r, c]) for r, c in sel])
