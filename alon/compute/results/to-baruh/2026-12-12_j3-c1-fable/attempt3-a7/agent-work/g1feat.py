import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [0, 1, 2, 3]
def fi(ch, row, col): return ch * 49 + row * 7 + col
feats = [(19,5,0),(19,5,1),(19,5,2),(37,6,0),(33,6,0),(33,6,1)]
Xs, xs, vs, es, ds = [], [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    Xs.append(f["feats"].astype(np.float32)); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call); ds.append(t["q"][:, 1] - t["q"][:, 0])
X = np.concatenate(Xs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es); d = np.concatenate(ds)
N = len(xb); static = np.zeros(N, bool)
for i in range(2, N):
    if ep[i-2] == ep[i] and xb[i] == xb[i-1] == xb[i-2]: static[i] = True
print("x bin | n | native d mean | " + " ".join(f"ch{c}[{r},{k}] mean(q20,max)" for c, r, k in feats))
for x0 in range(150, 330, 10):
    m = valid & (xb >= x0) & (xb < x0 + 10)
    if m.sum() < 5: continue
    print(f"{x0:4d} | {m.sum():3d} | {d[m].mean():+6.2f} | " + " ".join(f"{X[m, fi(c,r,k)].mean():4.2f}({np.quantile(X[m, fi(c,r,k)], .2):4.2f},{X[m, fi(c,r,k)].max():4.2f})" for c, r, k in feats))
for c, r, k in feats:
    a = X[:, fi(c, r, k)]
    m = valid & (a > 0.05)
    print(f"ch{c}[{r},{k}] active frames by x bin(100):", {int(b): int(n) for b, n in zip(*np.unique((xb[m] // 100) * 100, return_counts=True))}, "| static active:", int((m & static).sum()))
