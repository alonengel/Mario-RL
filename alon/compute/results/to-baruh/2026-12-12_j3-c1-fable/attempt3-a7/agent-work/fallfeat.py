import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz"); f = np.load(f"work/feats_{call:03d}.npz")
X = f["feats"].astype(np.float32); valid = f["valid"]; xb = t["x_before"]; pl = p["pl"]; ep = t["episode"]
state = np.load(f"work/state_{call:03d}.npy"); mrow = f["mrow"]
zone = valid & (pl >= 42) & (pl <= 72)
print("zone frames", zone.sum(), "ground", (zone & (state == 0)).sum(), "rising", (zone & (state == 1)).sum(), "falling", (zone & (state == 2)).sum(), "flat", (zone & (state == 3)).sum())
def show(name, a, b, n=18):
    ma, mb = X[a].mean(0), X[b].mean(0)
    fa, fb = (X[a] > 0.02).mean(0), (X[b] > 0.02).mean(0)
    score = np.abs(fa - fb)
    order = np.argsort(-score)[:n]
    print("==", name, a.sum(), "vs", b.sum())
    for i in order:
        c, r, k = i // 49, (i % 49) // 7, i % 7
        print(f"  ch{c}[{r},{k}]  frac active {fa[i]:.2f} vs {fb[i]:.2f}   mean {ma[i]:.2f} vs {mb[i]:.2f}")
show("falling vs rising", zone & (state == 2), zone & (state == 1))
show("falling vs ground", zone & (state == 2), zone & (state == 0))
show("ground vs airborne(any)", zone & (state == 0), zone & (state >= 1))
