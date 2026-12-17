"""Which hidden units differ between rising and falling Mario at the same height (tracker labels)?
python velunits.py CALLDIR:TRK[,CALLDIR:TRK]"""
import sys

import numpy as np

Hs, DY, ROW, X = [], [], [], []
for pair in sys.argv[1].split(","):
    d, tp = pair.split(":")
    t = np.load(f"{d}/trace.npz")
    tr = np.load(tp)
    row, col, ep = tr["row"], tr["col"], t["episode"]
    n = len(ep)
    ok = np.zeros(n, bool)
    ok[2:] = (ep[2:] == ep[:-2]) & (row[2:] >= 0) & (row[1:-1] >= 0) & (row[:-2] >= 0) \
        & (np.abs(col[2:] - col[1:-1]) <= 3) & (np.abs(col[1:-1] - col[:-2]) <= 3)
    i = np.flatnonzero(ok)
    dy = row[i] - row[i - 1]
    dy2 = row[i - 1] - row[i - 2]
    keep = np.sign(dy) == np.sign(dy2)  # consistent motion over two steps
    i, dy = i[keep], dy[keep]
    Hs.append(t["hidden"][i].astype(np.float32)); DY.append(dy); ROW.append(row[i]); X.append(t["x_before"][i])
H, DY, ROW = np.concatenate(Hs), np.concatenate(DY), np.concatenate(ROW)
air = (ROW >= 35) & (ROW <= 60)
up = air & (DY <= -2)
down = air & (DY >= 2)
print(f"labelled in-air decisions: rising {up.sum()}, falling {down.sum()}")
print("rows rising: mean %.1f  falling: mean %.1f" % (ROW[up].mean(), ROW[down].mean()))
alive = np.flatnonzero(H.max(0) > 0)
mu, md = H[up].mean(0), H[down].mean(0)
sd = np.sqrt(0.5 * (H[up].var(0) + H[down].var(0))) + 1e-6
dprime = (md - mu) / sd
o = alive[np.argsort(-np.abs(dprime[alive]))][:15]
print("unit  mean(rising) mean(falling)  d'   frac>0 rising/falling")
for h in o:
    print(f"h{h:3d}  {mu[h]:7.2f} {md[h]:7.2f}  {dprime[h]:5.2f}   {(H[up, h] > 0).mean():.2f}/{(H[down, h] > 0).mean():.2f}")
