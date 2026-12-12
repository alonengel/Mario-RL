import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=1, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
ep, xb = t["episode"], t["x_before"]; pl, pr = p["pl"], p["pr"]; mcol = f["mcol"]
for name, lo, hi in (("pit1", 960, 1110), ("pit2", 1250, 1385)):
    print("==", name)
    for e in range(30):
        m = (ep == e) & (xb >= lo) & (xb < hi) & (pl >= 0) & (pr < 83) & (pl > 0)
        if m.sum() < 3: continue
        KL = xb[m] + 3.048 * pl[m]; KR = xb[m] + 3.048 * (pr[m] + 1)
        mc = mcol[(ep == e) & (xb >= lo) & (xb < hi) & (mcol >= 0)]
        print(f"  ep {e:2d} n {m.sum():2d}  K_left mean {KL.mean():7.1f} (min {KL.min():.0f} max {KL.max():.0f})  K_right mean {KR.mean():7.1f}  mario col median {np.median(mc) if len(mc) else -1}")
