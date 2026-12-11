import numpy as np, sys
lo, hi = int(sys.argv[1]), int(sys.argv[2])
Fs, Xs, Ft = [], [], []
for call in ("000", "001", "002", "003"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Xs.append(t["x_before"][idx]); Ft.append(np.load(f"work/feet_{call}.npy")[idx])
Fe = np.concatenate(Fs); x = np.concatenate(Xs); feet = np.concatenate(Ft)
zone = (x >= lo) & (x <= hi)
far = (x < lo - 60) | (x > hi + 60)
mz = Fe[zone].mean(0); fz = (Fe[zone] > 0.1).mean(0)
mo = Fe[far].max(0); po = np.percentile(Fe[far], 99.9, axis=0)
sel = mz - po
o = np.argsort(sel)[::-1]
print(f"zone n={zone.sum()}, outside n={far.sum()}")
for f in o[:15]:
    print(f"  ch{f//49:2d} r{(f%49)//7} c{f%7}: zone mean {mz[f]:.2f} frac>0.1 {fz[f]:.2f} | outside p99.9 {po[f]:.2f} max {mo[f]:.2f}")
