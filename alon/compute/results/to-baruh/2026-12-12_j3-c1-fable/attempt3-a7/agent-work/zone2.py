import sys
import numpy as np
call = int(sys.argv[1]); nun = int(sys.argv[2])
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
H = np.load(f"work/off_H_{call}.npy"); d_new = np.load(f"work/off_d_{call}.npy"); d_old = t["q"][:,1]-t["q"][:,0]
xb = t["x_before"]; pl = p["pl"]; pr = p["pr"]; valid = f["valid"]
for name, lo, hi in (("pit1 approach", 940, 1105), ("pit2 approach", 1220, 1378)):
    print("==", name, " pl: n | per unit mean(min,max) | old d mean(min,max) | new d mean(min,max)")
    for v in range(72, 38, -1):
        m = valid & (xb >= lo) & (xb < hi) & (pl == v)
        if not m.any(): continue
        s = " ".join(f"{H[m,j].mean():6.1f}({H[m,j].min():5.1f},{H[m,j].max():5.1f})" for j in range(nun))
        print(f"  pl {v} n {m.sum():2d} | {s} | old {d_old[m].mean():+6.1f}({d_old[m].min():+6.1f},{d_old[m].max():+6.1f}) | new {d_new[m].mean():+6.1f}({d_new[m].min():+6.1f},{d_new[m].max():+6.1f})")
for name, lo, hi in (("after pit1", 1100, 1240), ("after pit2", 1380, 1530)):
    print("==", name, " R: n | last unit mean(min,max) | old d | new d")
    for R in range(48, 14, -1):
        m = valid & (xb >= lo) & (xb < hi) & (pr + 1 == R) & (pl >= 0)
        if not m.any(): continue
        j = nun - 1
        print(f"  R {R} n {m.sum():2d} x~{xb[m].mean():5.0f} | {H[m,j].mean():6.1f}({H[m,j].min():5.1f},{H[m,j].max():5.1f}) | old {d_old[m].mean():+6.1f}({d_old[m].min():+6.1f},{d_old[m].max():+6.1f}) | new {d_new[m].mean():+6.1f}({d_new[m].min():+6.1f},{d_new[m].max():+6.1f})")
