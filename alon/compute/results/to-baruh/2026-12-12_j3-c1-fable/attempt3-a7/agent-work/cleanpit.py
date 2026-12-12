import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32); valid = f["valid"]; xb = t["x_before"]; pl = p["pl"]
nop = valid & (pl < 0)
mx_n = X[nop].max(0); q999 = np.quantile(X[nop], 0.999, axis=0)
pit = valid & (pl >= 0)
mx_p = X[pit].max(0)
cand = np.where((q999 < 0.03) & (mx_p > 0.4))[0]
print(len(cand), "clean candidates")
for i in cand:
    c, r, k = i // 49, (i % 49) // 7, i % 7
    rows = []
    for name, lo, hi in (("p1", 940, 1140), ("p2", 1220, 1420)):
        vals = []
        for v in range(72, 36, -2):
            m = valid & (xb >= lo) & (xb < hi) & ((pl == v) | (pl == v + 1))
            vals.append(X[m, i].mean() if m.any() else np.nan)
        rows.append(" ".join(f"{a:.2f}" if a > 0.005 else " .  " for a in vals))
    print(f"ch{c}[{r},{k}] nopit max {mx_n[i]:.2f} q999 {q999[i]:.3f}\n    pit1 pl72..38: {rows[0]}\n    pit2 pl72..38: {rows[1]}")
