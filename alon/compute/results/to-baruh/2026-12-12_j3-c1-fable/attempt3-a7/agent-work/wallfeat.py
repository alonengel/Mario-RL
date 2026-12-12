import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=1, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]
feats = [(25,6,3),(25,6,4),(8,5,4),(8,5,3),(12,5,4),(60,5,4),(62,4,3),(49,6,3),(34,5,3),(10,5,3)]
Xs, xs, vs, es, acts, sts = [], [], [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    Xs.append(f["feats"].astype(np.float32).reshape(-1, 64, 7, 7)); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call); acts.append(t["action"])
X = np.concatenate(Xs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es); act = np.concatenate(acts)
N = len(xb)
static = np.zeros(N, bool)
for i in range(4, N):
    if ep[i-4] == ep[i] and np.all(np.diff(xb[i-4:i+1]) == 0): static[i] = True
moving = np.zeros(N, bool)
for i in range(4, N):
    if ep[i-4] == ep[i] and np.all(np.diff(xb[i-4:i+1]) >= 5): moving[i] = True
print("static", static.sum(), "moving", moving.sum())
for c, r, k in feats:
    a = X[:, c, r, k]
    s = a[static & valid]; m = a[moving & valid]
    print(f"ch{c}[{r},{k}]: static active {np.mean(s > 0.3):.2f} mean {s.mean():.2f} q50 {np.median(s):.2f} q90 {np.quantile(s, .9):.2f} | moving active(>0.3) {np.mean(m > 0.3):.4f} q99 {np.quantile(m, .99):.2f} max {m.max():.2f} | static by obstacle x: " +
          " ".join(f"{o}:{np.mean(a[static & valid & (np.abs(xb - o) < 12)] > 0.3):.2f}" for o in (433, 594, 721, 897, 2160, 2224, 2355, 2370, 2402)))
