import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = load(call); S = np.load(f"work/S{call}.npy"); M = np.load(f"work/M{call}.npy"); E = np.load(f"work/E{call}.npy")
code = t["hidden"][:, :32]
n = len(S)
ep = t["episode"]; same = np.r_[False, ep[1:] == ep[:-1]]
row = M[:, 0]; h = 67 - row
vy = np.r_[0, row[1:] - row[:-1]]; vy[~same] = 0        # + = moving down
dx = np.r_[0, t["x_before"][1:] - t["x_before"][:-1]]; dx[~same] = 0
air = (h > 1.5)
rising = air & (vy < -0.5); falling = air & (vy > 0.5)
en = (E[:, 2] > 300) & (E[:, 1] > M[:, 1] + 3)
gap = np.where(en, E[:, 1] - M[:, 1], np.nan)
prevA = np.r_[False, np.isin(t["action"][:-1], [2, 4, 5, 7, 9])]; prevA[~same] = False
np.set_printoptions(linewidth=250, precision=2, suppress=True)
print("frames", n, "air", air.sum(), "rising", rising.sum(), "falling", falling.sum(), "enemy ahead", en.sum())
def corr(a, b, mask=None):
    if mask is not None: a, b = a[mask], b[mask]
    a = a - a.mean(); b = b - b.mean()
    return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)
names = ["h", "vy", "air", "rising", "falling", "x", "dx", "msx", "enemy", "gap|en", "prevA"]
vals = [h, vy, air.astype(float), rising.astype(float), falling.astype(float), t["x_before"].astype(float), dx, t["x_before"] - S, en.astype(float), None, prevA.astype(float)]
print("dim  " + "  ".join(f"{s:>7s}" for s in names))
for d in range(32):
    r = []
    for nm, v in zip(names, vals):
        if nm == "gap|en": r.append(corr(code[en, d], gap[en]))
        else: r.append(corr(code[:, d], v, same))
    print(f"{d:3d}  " + "  ".join(f"{x:7.2f}" for x in r))
