import numpy as np
Fs, Xs, Ft = [], [], []
for call in ("000", "001", "002", "003"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32).reshape(-1, 64, 7, 7)); Xs.append(t["x_before"][idx]); Ft.append(np.load(f"work/feet_{call}.npy")[idx])
F4 = np.concatenate(Fs); x = np.concatenate(Xs); feet = np.concatenate(Ft)
s = F4[:, 25, 3, 1] + F4[:, 25, 3, 2]
for name, m in (("1400-1429", (x >= 1400) & (x < 1430)), ("1430-1449", (x >= 1430) & (x < 1450)), ("1450-1469", (x >= 1450) & (x < 1470)),
                ("1470-1489", (x >= 1470) & (x < 1490)), ("1490-1510", (x >= 1490) & (x <= 1510)),
                ("1950-2060", (x >= 1950) & (x <= 2060)), ("elsewhere", (x < 1380) | ((x > 1520) & (x < 1950)) | (x > 2060))):
    v = s[m]
    print(f"{name:10s} n={m.sum():5d}  c1+c2 mean {v.mean():.2f}  p10 {np.percentile(v,10):.2f}  p50 {np.percentile(v,50):.2f}  p90 {np.percentile(v,90):.2f}  max {v.max():.2f}  frac>0.25 {np.mean(v>0.25):.2f}")
