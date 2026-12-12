import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=1, suppress=True)
call = int(sys.argv[1]); e = int(sys.argv[2]); x0 = int(sys.argv[3]); x1 = int(sys.argv[4])
feats = [(25,6,3),(25,6,4),(8,5,4),(8,5,3),(62,4,3),(49,6,3),(12,5,4),(60,5,4),(34,5,3),(47,6,3),(63,4,3),(5,6,3)]
t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32).reshape(-1, 64, 7, 7); ep, xb, act, st = t["episode"], t["x_before"], t["action"], t["step"]
m = np.where((ep == e) & (xb >= x0) & (xb <= x1))[0]
print("step x act mrow | " + " ".join(f"{c}[{r},{k}]" for c, r, k in feats))
for i in m:
    print(f"{st[i]:4d} {xb[i]:5d} {act[i]} r{f['mrow'][i]:3d} | " + "  ".join(f"{X[i,c,r,k]:5.2f}" for c, r, k in feats))
