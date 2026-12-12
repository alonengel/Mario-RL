import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32); valid = f["valid"]
xb = t["x_before"]; pl, pr = p["pl"], p["pr"]
far = valid & (pl >= 72) & (pl <= 80)
print("far-pit frames", far.sum())
nop = valid & (pl < 0)
mu_f = X[far].mean(0); mn_f = X[far].min(0)
mu_n = X[nop].mean(0); q99 = np.quantile(X[nop], 0.99, axis=0); frac_n = (X[nop] > 0).mean(0)
frac_f = (X[far] > 0).mean(0)
score = (mu_f - mu_n) / (X[nop].std(0) + 0.05)
order = np.argsort(-score)[:30]
for i in order:
    c, r, k = i // 49, (i % 49) // 7, i % 7
    print(f"feat {i:4d} ch {c:2d} row {r} col {k}: far mean {mu_f[i]:.2f} min {mn_f[i]:.2f} frac>0 {frac_f[i]:.2f} | nopit mean {mu_n[i]:.3f} q99 {q99[i]:.2f} frac>0 {frac_n[i]:.3f}")
