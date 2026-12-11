import numpy as np
Fs, Xs, Ft, Es = [], [], [], []
for call in ("000", "001", "002", "003", "004"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Xs.append(t["x_before"][idx]); Ft.append(np.load(f"work/feet_{call}.npy")[idx])
Fe = np.concatenate(Fs); x = np.concatenate(Xs)
zone = (x >= 1600) & (x <= 1660)
ref = (x >= 1520) & (x <= 1590)
far = (x < 1580) | (x > 1700)
mz = Fe[zone].mean(0); po = np.percentile(Fe[far], 99.5, axis=0); mx = Fe[far].max(0)
sel = mz - po
o = np.argsort(sel)[::-1]
print("zone n", zone.sum(), "far n", far.sum())
for f in o[:14]:
    print(f"  ch{f//49:2d} r{(f%49)//7} c{f%7}: zone mean {mz[f]:.2f} frac>0.1 {(Fe[zone][:,f]>0.1).mean():.2f} | outside p99.5 {po[f]:.2f} max {mx[f]:.2f}")
