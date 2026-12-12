import sys
import numpy as np
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
H = np.load("work/offline_H.npy"); d_new = np.load("work/offline_dnew.npy")
ep, xb, st = t["episode"], t["x_before"], t["step"]; pl = p["pl"]; d_old = t["q"][:,1]-t["q"][:,0]
m = np.where(f["valid"] & (pl < 0) & (H.max(1) > 0))[0]
print(len(m), "no-pit frames with a new unit active")
for i in m:
    print(f"ep {ep[i]:2d} step {st[i]:4d} x {xb[i]:4d} old {d_old[i]:+6.2f} new {d_new[i]:+6.2f} units {H[i]}")
