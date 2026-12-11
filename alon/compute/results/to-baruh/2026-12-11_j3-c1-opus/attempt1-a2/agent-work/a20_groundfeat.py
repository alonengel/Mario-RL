import numpy as np
t = dict(np.load("log/calls/000/trace.npz"))
z = np.load("work/feats_000.npz"); idx = z["idx"]; Fe = z["F"].astype(np.float32)
x = t["x_before"][idx]; feet = np.load("work/feet_000.npy")[idx]
ground = feet >= 70; air = (feet <= 64)
print("ground", ground.sum(), "air", air.sum())
mg, ma = Fe[ground].mean(0), Fe[air].mean(0)
sg, sa = Fe[ground].std(0), Fe[air].std(0)
sep = (mg - ma) / np.sqrt(0.5 * (sg**2 + sa**2) + 1e-3)
o = np.argsort(sep)[::-1]
print("features higher on ground (feature: ch,r,c  sep  mean_g mean_a  frac>0 g/a):")
for f in o[:15]:
    ch, r, c = f // 49, (f % 49) // 7, f % 7
    print(f"  {f:4d}: ch{ch:2d} r{r} c{c}  {sep[f]:+.2f}  {mg[f]:.2f} {ma[f]:.2f}  {np.mean(Fe[ground][:,f]>0):.2f}/{np.mean(Fe[air][:,f]>0):.2f}")
print("features higher in air:")
for f in o[::-1][:15]:
    ch, r, c = f // 49, (f % 49) // 7, f % 7
    print(f"  {f:4d}: ch{ch:2d} r{r} c{c}  {sep[f]:+.2f}  {mg[f]:.2f} {ma[f]:.2f}  {np.mean(Fe[ground][:,f]>0):.2f}/{np.mean(Fe[air][:,f]>0):.2f}")
