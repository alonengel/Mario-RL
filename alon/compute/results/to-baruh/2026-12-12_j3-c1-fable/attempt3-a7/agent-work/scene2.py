"""Features that are active in (nearly) every frame of an x-window and rarely elsewhere (lenient)."""
import sys
import numpy as np
calls = [int(c) for c in sys.argv[1].split(",")]; x0 = int(sys.argv[2]); x1 = int(sys.argv[3])
Xs, xs, vs, es = [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    Xs.append(f["feats"].astype(np.float32)); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call)
X = np.concatenate(Xs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es)
N = len(xb); static = np.zeros(N, bool)
for i in range(2, N):
    if ep[i-2] == ep[i] and xb[i] == xb[i-1] == xb[i-2]: static[i] = True
inw = valid & (xb >= x0) & (xb <= x1); out = valid & ((xb < x0 - 40) | (xb > x1 + 40))
q10 = np.quantile(X[inw], 0.10, axis=0); fout = (X[out] > np.maximum(0.5 * q10, 0.03)[None]).mean(0)
ok = np.where(q10 > 0.05)[0]
order = ok[np.argsort(fout[ok])][:25]
print("frames in window", inw.sum(), "| candidates with q10>0.05:", len(ok))
for i in order:
    c, r, k = i // 49, (i % 49) // 7, i % 7
    a = X[:, i]; thr = max(0.5 * q10[i], 0.03)
    mo = out & (a > thr)
    prof = " ".join(f"{a[valid & (xb >= s) & (xb < s + 10)].mean():.2f}" for s in range(x0 - 40, x1 + 41, 10))
    print(f"ch{c}[{r},{k}] in-window q10 {q10[i]:.2f} mean {a[inw].mean():.2f} | outside active {fout[i]:.4f} static {int((mo & static).sum())} x bins {np.unique((xb[mo] // 100) * 100).tolist()[:12]} | profile from {x0-40}: {prof}")
