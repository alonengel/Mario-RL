import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); valid = np.load(f"work/feats_{call}.npz")["valid"]
ep = t["episode"]; x = t["x_before"]; h = np.load(f"work/h_{call}.npy"); q = t["q"]; dq = q[:, 1] - q[:, 0]; rnd = t["random"]
n = len(h)
prev_ok = np.zeros(n, bool); prev_ok[1:] = (ep[1:] == ep[:-1]) & (h[1:] >= 0) & (h[:-1] >= 0) & (h[1:] <= 30) & (h[:-1] <= 30)
dh = np.zeros(n); dh[1:] = h[1:] - h[:-1]
stall = np.zeros(n, bool); stall[1:] = (ep[1:] == ep[:-1]) & (np.abs(x[1:] - x[:-1]) <= 1)
base = valid & prev_ok & (x > 150) & ~stall
for name, m in (("rising (dh>=3)", base & (dh >= 3)), ("near apex (|dh|<=2, h>=6)", base & (np.abs(dh) <= 2) & (h >= 6)),
                ("falling (dh<=-3)", base & (dh <= -3)), ("ground (h<=1,|dh|<=1)", base & (h <= 1) & (np.abs(dh) <= 1)),
                ("stalled", valid & stall)):
    v = dq[m]
    print(f"{name:28s} n {m.sum():5d} mean {v.mean():+.2f} pct[10,25,50,75,90] {np.percentile(v, [10,25,50,75,90])} frac>0 {np.mean(v>0):.2f} frac |dq|<0.5 {np.mean(np.abs(v)<0.5):.2f}")
