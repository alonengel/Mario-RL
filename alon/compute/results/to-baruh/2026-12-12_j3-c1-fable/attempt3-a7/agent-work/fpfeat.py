import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32).reshape(-1, 64, 7, 7); valid = f["valid"]; xb = t["x_before"]; pl = p["pl"]
nop = valid & (pl < 0)
feats = [(40,6,6),(43,6,6),(3,6,6),(40,6,5),(43,6,5),(3,6,5),(37,6,6),(37,6,5),(33,6,6),(19,5,6),(40,6,4),(43,6,4),(40,6,3),(37,6,4),(33,6,5),(19,5,5),(3,6,4),(43,6,3)]
for c, r, k in feats:
    a = X[:, c, r, k]
    m = nop & (a > 0.02)
    xs = np.unique((xb[m] // 20) * 20)
    print(f"ch{c}[{r},{k}]: no-pit active frac {m.sum()/nop.sum():.4f} max {a[nop].max():.2f} mean-when-active {a[m].mean() if m.any() else 0:.2f} | x bins: {xs.tolist()}")
