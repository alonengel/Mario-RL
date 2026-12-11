import numpy as np, sys
lo, hi = int(sys.argv[1]), int(sys.argv[2])
calls = ("000", "001", "002", "003", "004")
Fs, Xs = [], []
for call in calls:
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Xs.append(t["x_before"][idx])
Fe = np.concatenate(Fs); x = np.concatenate(Xs)
zone = (x >= lo) & (x <= hi)
far = (x < lo - 50) | (x > hi + 50)
mz = Fe[zone].mean(0); p10 = np.percentile(Fe[zone], 20, axis=0); po = np.percentile(Fe[far], 99.9, axis=0); mx = Fe[far].max(0)
sel = p10 - po
o = np.argsort(sel)[::-1]
print("zone n", zone.sum())
for f in o[:12]:
    print(f"  ch{f//49:2d} r{(f%49)//7} c{f%7}: zone mean {mz[f]:.2f} p20 {p10[f]:.2f} | outside p99.9 {po[f]:.2f} max {mx[f]:.2f}")
