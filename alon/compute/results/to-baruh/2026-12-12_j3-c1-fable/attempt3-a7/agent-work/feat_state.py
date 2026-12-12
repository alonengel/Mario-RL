import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
f = np.load(f"work/feats_{call:03d}.npz"); state = np.load(f"work/state_{call:03d}.npy")
X = f["feats"].astype(np.float32); valid = f["valid"]
ok = valid & (state >= 0)
def sep(a, b):
    ma, mb = X[a].mean(0), X[b].mean(0)
    s = np.sqrt((X[a].var(0) + X[b].var(0)) / 2 + 1e-6)
    return (ma - mb) / s, ma, mb
g = ok & (state == 0); r = ok & (state == 1); fa = ok & (state == 2); air = ok & (state >= 1)
for name, a, b in (("ground vs air", g, air), ("rising vs falling", r, fa), ("rising vs ground", r, g)):
    s, ma, mb = sep(a, b)
    order = np.argsort(-np.abs(s))[:25]
    print("==", name)
    for i in order:
        c, rr, cc = i // 49, (i % 49) // 7, i % 7
        fa_ = (X[a, i] > 0).mean(); fb_ = (X[b, i] > 0).mean()
        print(f"  feat {i:4d} ch {c:2d} row {rr} col {cc}  sep {s[i]:+.2f}  mean {ma[i]:.3f} vs {mb[i]:.3f}  frac>0 {fa_:.2f} vs {fb_:.2f}")
