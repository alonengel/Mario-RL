import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=1, suppress=True)
call = int(sys.argv[1]); units = [int(u) for u in sys.argv[2].split(",")]
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
H = np.load("work/offline_H.npy"); d_new = np.load("work/offline_dnew.npy"); d_old = t["q"][:,1]-t["q"][:,0]
xb = t["x_before"]; pl = p["pl"]; valid = f["valid"]
for name, lo, hi in (("pit1", 940, 1140), ("pit2", 1220, 1420)):
    print("==", name, " pl: n | per unit mean(min,max) | old d mean(min) | new d mean(min,max)")
    for v in range(73, 38, -1):
        m = valid & (xb >= lo) & (xb < hi) & (pl == v)
        if not m.any(): continue
        s = " ".join(f"{H[m,j].mean():6.1f}({H[m,j].min():5.1f},{H[m,j].max():5.1f})" for j in range(len(units)))
        print(f"  pl {v} n {m.sum():2d} | {s} | old {d_old[m].mean():+5.1f}({d_old[m].min():+5.1f}) | new {d_new[m].mean():+6.1f}({d_new[m].min():+6.1f},{d_new[m].max():+6.1f})")
