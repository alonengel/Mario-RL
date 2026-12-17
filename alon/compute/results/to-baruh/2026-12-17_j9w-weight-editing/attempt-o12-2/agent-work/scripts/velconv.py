"""Conv-feature separation of rising vs falling Mario (tracker labels).
python velconv.py CALLDIR:FEATS:TRK[,...]"""
import sys

import numpy as np

F, DY, ROW, COL = [], [], [], []
for trip in sys.argv[1].split(","):
    d, fp, tp = trip.split(":")
    t = np.load(f"{d}/trace.npz")
    f = np.load(fp)
    tr = np.load(tp)
    idx, feats = f["idx"], f["feats"]
    row, col, ep = tr["row"], tr["col"], t["episode"]
    pos = {int(i): k for k, i in enumerate(idx)}
    for i in idx:
        if i < 2 or ep[i] != ep[i - 2] or min(row[i], row[i - 1], row[i - 2]) < 0:
            continue
        if abs(col[i] - col[i - 1]) > 3 or abs(col[i - 1] - col[i - 2]) > 3:
            continue
        dy, dy2 = row[i] - row[i - 1], row[i - 1] - row[i - 2]
        if np.sign(dy) != np.sign(dy2):
            continue
        F.append(feats[pos[int(i)]].astype(np.float32)); DY.append(dy); ROW.append(row[i]); COL.append(col[i])
F, DY, ROW, COL = np.array(F), np.array(DY), np.array(ROW), np.array(COL)
air = (ROW >= 35) & (ROW <= 62)
up, dn = air & (DY <= -2), air & (DY >= 2)
print("rising", up.sum(), "falling", dn.sum(), " cols of Mario: median", np.median(COL[air]))
mu, md = F[up].mean(0), F[dn].mean(0)
sd = np.sqrt(0.5 * (F[up].var(0) + F[dn].var(0))) + 1e-6
dp = (md - mu) / sd
o = np.argsort(-np.abs(dp))[:20]
for j in o:
    c, r = divmod(j, 49)
    r, cc = divmod(r, 7)
    print(f"feat {j:4d} (ch {c:2d}, r {r}, c {cc})  rising {mu[j]:6.2f}  falling {md[j]:6.2f}  d' {dp[j]:5.2f}  frac>0 up/down {(F[up, j] > 0).mean():.2f}/{(F[dn, j] > 0).mean():.2f}")
