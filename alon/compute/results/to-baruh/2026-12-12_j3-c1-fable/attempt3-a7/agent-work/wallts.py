import sys
import numpy as np
call = int(sys.argv[1]); e = int(sys.argv[2]); x0 = int(sys.argv[3]); x1 = int(sys.argv[4]); n = int(sys.argv[5])
feats = [(25,6,3),(34,5,3),(62,4,3),(8,5,4),(12,5,4),(60,5,4),(10,5,3)]
t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32).reshape(-1, 64, 7, 7); ep, xb, act, st, rnd = t["episode"], t["x_before"], t["action"], t["step"], t["random"]
d = t["q"][:, 1] - t["q"][:, 0]
m = np.where((ep == e) & (xb >= x0) & (xb <= x1))[0][:n]
print("step    x a   d    mrow | " + " ".join(f"{c}[{r},{k}]" for c, r, k in feats))
for i in m:
    print(f"{st[i]:4d} {xb[i]:5d} {act[i]}{'R' if rnd[i] else ' '} {d[i]:+5.1f} r{f['mrow'][i]:3d} | " + "  ".join(f"{X[i,c,r,k]:6.2f}" for c, r, k in feats))
