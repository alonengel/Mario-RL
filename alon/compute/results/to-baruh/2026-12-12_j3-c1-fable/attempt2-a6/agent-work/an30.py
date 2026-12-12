import numpy as np, sys
sys.path.insert(0, "work")
from goomba_det import goomba_cols
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz")
H = t["hidden"].astype(np.float32); x = t["x_before"]; P = t["picture"]
w = dict(np.load("log/steps/02/network.npz")); d = w["9.weight"][1] - w["9.weight"][0]
near = np.array([min([c for c in goomba_cols(p) if c >= 46], default=-1) for p in P])
units = [376, 375, 205, 448, 416, 398, 362, 196, 5, 485, 374, 442, 483, 290, 489, 122, 277, 342, 172, 170, 244, 13, 67]
bins = [46, 50, 54, 58, 62, 66, 70, 74, 78, 84]
print("unit  diff | mean act by nearest-goomba col bin", bins[:-1], "| none | top x-bins(100) by mean act")
for u in units:
    row = [H[(near >= bins[i]) & (near < bins[i+1]), u].mean() for i in range(len(bins)-1)]
    none = H[near < 0, u].mean()
    xb = x // 100 * 100
    xm = {int(b): H[xb == b, u].mean() for b in np.unique(xb)}
    top = sorted(xm.items(), key=lambda kv: -kv[1])[:4]
    print(f"{u:4d} {d[u]:+.2f} | " + " ".join(f"{v:5.2f}" for v in row) + f" | {none:5.2f} | " + " ".join(f"{k}:{v:.2f}" for k, v in top))
