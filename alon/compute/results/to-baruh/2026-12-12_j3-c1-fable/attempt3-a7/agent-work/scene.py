"""Find conv3 features that are active in a given x-window (all games) and silent elsewhere."""
import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]; x0 = int(sys.argv[2]); x1 = int(sys.argv[3])
Xs, xs, vs, es = [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    Xs.append(f["feats"].astype(np.float32)); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call)
X = np.concatenate(Xs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es)
inw = valid & (xb >= x0) & (xb <= x1); out = valid & ((xb < x0 - 60) | (xb > x1 + 60))
print("frames in window", inw.sum(), "outside", out.sum(), "episodes in window", len(np.unique(ep[inw])))
fin = (X[inw] > 0.05).mean(0); q999 = np.quantile(X[out], 0.999, axis=0); mx = X[out].max(0); fout = (X[out] > 0.05).mean(0)
score = fin - 50 * fout
for i in np.argsort(-score)[:20]:
    c, r, k = i // 49, (i % 49) // 7, i % 7
    # x-profile inside window
    prof = []
    for a in range(x0 - 28, x1 + 29, 14):
        m = valid & (xb >= a) & (xb < a + 14)
        prof.append(X[m, i].mean() if m.any() else np.nan)
    print(f"ch{c}[{r},{k}] in-window active {fin[i]:.2f} mean {X[inw, i].mean():.2f} | outside active {fout[i]:.4f} max {mx[i]:.2f} | profile from x={x0-28} step 14: " + " ".join(f"{v:.2f}" for v in prof))
