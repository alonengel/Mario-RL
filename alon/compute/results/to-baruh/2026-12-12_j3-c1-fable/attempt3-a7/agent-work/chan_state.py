import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
f = np.load(f"work/feats_{call:03d}.npz"); state = np.load(f"work/state_{call:03d}.npy")
X = f["feats"].astype(np.float32).reshape(-1, 64, 7, 7); valid = f["valid"]
ok = valid & (state >= 0)
P = X[:, :, :, 1:6].sum((2, 3))   # pooled over rows, cols 1..5
names = ["ground", "rising", "falling", "airflat"]
print("chan  mean: ground rising falling airflat |  sep(rising vs ground)  sep(rising vs falling)  sep(air vs ground)")
res = []
for c in range(64):
    mu = [P[ok & (state == s), c].mean() for s in range(4)]
    sd = [P[ok & (state == s), c].std() + 1e-6 for s in range(4)]
    s_rg = (mu[1]-mu[0]) / np.sqrt((sd[1]**2+sd[0]**2)/2)
    s_rf = (mu[1]-mu[2]) / np.sqrt((sd[1]**2+sd[2]**2)/2)
    air = ok & (state >= 1); g = ok & (state == 0)
    s_ag = (P[air, c].mean()-P[g, c].mean()) / np.sqrt((P[air, c].var()+P[g, c].var())/2 + 1e-9)
    res.append((c, mu, s_rg, s_rf, s_ag))
for c, mu, a, b, d in sorted(res, key=lambda r: -abs(r[2])):
    print(f"{c:3d}   " + " ".join(f"{m:7.2f}" for m in mu) + f"   | {a:+.2f}   {b:+.2f}   {d:+.2f}")
