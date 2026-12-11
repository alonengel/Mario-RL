import numpy as np
Fs, Xs, Ft = [], [], []
for call in ("000", "001", "002"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Xs.append(t["x_before"][idx]); Ft.append(np.load(f"work/feet_{call}.npy")[idx])
Fe = np.concatenate(Fs).reshape(-1, 64, 7, 7); x = np.concatenate(Xs); feet = np.concatenate(Ft)
g = lambda ch, r, c: Fe[:, ch, r, c]
G = g(63, 4, 3) + g(63, 4, 4)
for name, lo, hi in (("pit1 zone 1040-1104", 1040, 1104), ("pit2 zone 1320-1376", 1320, 1376), ("elsewhere", 0, 0)):
    if lo:
        zone = (x >= lo) & (x <= hi)
    else:
        zone = ~(((x >= 990) & (x <= 1160)) | ((x >= 1270) & (x <= 1440)))
    print(name)
    for lab, m in (("ground f>=70", feet >= 70), ("low air 64-69", (feet >= 64) & (feet < 70)), ("air 55-63", (feet >= 55) & (feet < 64)), ("high air <55", feet < 55)):
        mm = zone & m
        if mm.sum():
            print(f"   {lab:14s} n={mm.sum():4d}  ch63r4(c3+c4) mean {G[mm].mean():.3f}  frac>0.05 {np.mean(G[mm]>0.05):.2f}  frac>0.1 {np.mean(G[mm]>0.1):.2f}")
