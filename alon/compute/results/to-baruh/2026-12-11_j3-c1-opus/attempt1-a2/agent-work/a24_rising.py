import numpy as np
t = dict(np.load("log/calls/000/trace.npz"))
z = np.load("work/feats_000.npz"); idx = z["idx"]; Fe = z["F"].astype(np.float32)
feet_all = np.load("work/feet_000.npy"); ep_all = t["episode"]
f0 = feet_all[idx]; f1 = feet_all[idx - 1]; f2 = feet_all[idx - 2]
same = (ep_all[idx] == ep_all[idx - 2])
rising = same & (f0 <= f1 - 2) & (f1 <= f2) & (f0 <= 67)
falling = same & (f0 >= f1 + 2) & (f0 <= 69)
ground = same & (f0 >= 70) & (f1 >= 70)
print("rising", rising.sum(), "falling", falling.sum(), "ground", ground.sum())
def sep(A, B):
    ma, mb = Fe[A].mean(0), Fe[B].mean(0); sa, sb = Fe[A].std(0), Fe[B].std(0)
    return (ma - mb) / np.sqrt(0.5 * (sa**2 + sb**2) + 1e-3), ma, mb
s1, mr, mf = sep(rising, falling)
o = np.argsort(s1)[::-1]
print("features higher when rising than falling:")
for f in o[:12]:
    ch, r, c = f // 49, (f % 49) // 7, f % 7
    print(f"  ch{ch:2d} r{r} c{c}: sep {s1[f]:+.2f} rise {mr[f]:.2f} fall {mf[f]:.2f} ground {Fe[ground][:, f].mean():.2f}  frac>0 rise {np.mean(Fe[rising][:,f]>0):.2f} fall {np.mean(Fe[falling][:,f]>0):.2f} gnd {np.mean(Fe[ground][:,f]>0):.2f}")
print("features higher when falling than rising:")
for f in o[::-1][:8]:
    ch, r, c = f // 49, (f % 49) // 7, f % 7
    print(f"  ch{ch:2d} r{r} c{c}: sep {s1[f]:+.2f} rise {mr[f]:.2f} fall {mf[f]:.2f} ground {Fe[ground][:, f].mean():.2f}")
