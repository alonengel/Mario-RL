import numpy as np
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); d = w["9.weight"][1] - w["9.weight"][0]
feet = np.load("work/feet_000.npy"); ep = t["episode"]; n = len(ep)
f0 = feet; f1 = np.r_[np.nan, feet[:-1]]; f2 = np.r_[np.nan, np.nan, feet[:-2]]
same = np.r_[False, False, ep[2:] == ep[:-2]]
rising = same & (f0 <= f1 - 2) & (f1 <= f2) & (f0 <= 67)
falling = same & (f0 >= f1 + 2) & (f0 <= 69)
ground = same & (f0 >= 70) & (f1 >= 70)
print("rising", rising.sum(), "falling", falling.sum(), "ground", ground.sum())
q = t["q"]; dq = q[:, 1] - q[:, 0]
print(f"dq mean: rising {dq[rising].mean():+.2f} (frac<0 {np.mean(dq[rising]<0):.2f}), falling {dq[falling].mean():+.2f}, ground {dq[ground].mean():+.2f}")
mr, mf, mg = H[rising].mean(0), H[falling].mean(0), H[ground].mean(0)
pr, pf, pg = (H[rising] > 0).mean(0), (H[falling] > 0).mean(0), (H[ground] > 0).mean(0)
score = mr - np.maximum(mf, mg)
o = np.argsort(score)[::-1]
print("unit   d    act: rise  fall  gnd   | frac>0: rise fall gnd")
for u in o[:15]:
    print(f"{u:4d} {d[u]:+5.2f}      {mr[u]:5.2f} {mf[u]:5.2f} {mg[u]:5.2f} |        {pr[u]:.2f} {pf[u]:.2f} {pg[u]:.2f}")
