import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]
Xs, Gs, vs, xs = [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    Xs.append(f["feats"].astype(np.float32)); Gs.append(np.load(f"work/goomba_{call:03d}.npy")); vs.append(f["valid"]); xs.append(t["x_before"])
X = np.concatenate(Xs).reshape(-1, 64, 7, 7); G = np.concatenate(Gs); valid = np.concatenate(vs); xb = np.concatenate(xs)
ng = (G >= 0).sum(1)
none = valid & (ng == 0)
one = valid & (ng == 1)
print("frames: none", none.sum(), "one", one.sum(), "two+", (valid & (ng >= 2)).sum())
g = G[:, 0]
bins = [(a, a + 6) for a in range(48, 84, 6)]
res = []
for ch in range(64):
    for r in (5, 6):
        for k in range(4, 7):
            a = X[:, ch, r, k]
            base = a[none]
            q99 = np.quantile(base, 0.99)
            tab = [a[one & (g >= lo) & (g < hi)].mean() if (one & (g >= lo) & (g < hi)).sum() > 5 else np.nan for lo, hi in bins]
            mins = [np.quantile(a[one & (g >= lo) & (g < hi)], 0.1) if (one & (g >= lo) & (g < hi)).sum() > 5 else np.nan for lo, hi in bins]
            best = np.nanmax(mins)
            res.append((best - q99, ch, r, k, q99, base.mean(), tab, mins))
res.sort(key=lambda r: -r[0])
print("goomba col bins:", bins)
for sc, ch, r, k, q99, bm, tab, mins in res[:25]:
    print(f"ch{ch}[{r},{k}] score {sc:+.2f} | no-goomba mean {bm:.3f} q99 {q99:.2f} | mean by goomba col: " + " ".join(f"{v:.2f}" for v in tab) + " | q10: " + " ".join(f"{v:.2f}" for v in mins))
