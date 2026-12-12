import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32).reshape(-1, 64, 7, 7); valid = f["valid"]
xb = t["x_before"]; pl, pr = p["pl"], p["pr"]
feats = [(40,6,6),(40,6,5),(40,6,4),(40,6,3),(43,6,6),(43,6,5),(43,6,4),(37,6,6),(37,6,5),(3,6,6),(3,6,5),(33,6,6),(19,5,6)]
for name, lo, hi in (("pit1", 940, 1140), ("pit2", 1220, 1420)):
    print("==", name, "   cols: " + "  ".join(f"{c}:{r},{k}" for c, r, k in feats))
    for v in range(84, 28, -1):
        m = valid & (xb >= lo) & (xb < hi) & (pl == v)
        if m.sum() == 0: continue
        vals = [X[m, c, r, k] for c, r, k in feats]
        print(f"  pl {v:2d} n {m.sum():3d} width {np.mean(pr[m]-pl[m]+1):4.1f} | " + " ".join(f"{a.mean():4.2f}({a.min():4.2f})" for a in vals))
