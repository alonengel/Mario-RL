import sys
import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act = t["episode"], t["step"], t["x_before"], t["q"], t["action"]
H = t["hidden"].astype(np.float32)
maxq = q.max(1)
for u in [int(s) for s in sys.argv[1].split(",")]:
    a = H[:, u]
    print(f"unit {u}: active in {np.mean(a>0)*100:.0f}% of decisions")
    for lo, hi in [(-100, 5), (5, 20), (20, 50), (50, 80), (80, 200)]:
        m = (maxq >= lo) & (maxq < hi)
        print(f"   maxQ[{lo},{hi}) n={m.sum():5d} active {np.mean(a[m]>0)*100:5.1f}%  mean {a[m].mean():6.2f}  p90 {np.percentile(a[m],90):6.2f}  max {a[m].max():6.2f}")
    m = (maxq > 20) & (a > 3)
    if m.sum():
        hist = np.histogram(xb[m], bins=[0, 200, 400, 600, 700, 760, 880, 960, 1200, 1500, 2000, 3200])
        print("   x-histogram where active>3 and maxQ>20:", dict(zip([f"{b}" for b in hist[1][:-1]], hist[0])))
