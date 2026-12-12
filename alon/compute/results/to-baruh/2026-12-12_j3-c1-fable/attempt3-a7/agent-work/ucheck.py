"""Offline check of the 'un-stick' unit U on all stored frames."""
import sys, json
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
spec = json.loads(sys.argv[1]); bias = float(sys.argv[2]); calls = [int(c) for c in sys.argv[3].split(",")]
def fi(ch, row, col): return ch * 49 + row * 7 + col
Xs, xs, vs, es, ds, acts, mrows = [], [], [], [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
    Xs.append(f["feats"].astype(np.float32)); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call)
    ds.append(t["q"][:, 1] - t["q"][:, 0]); acts.append(t["action"]); mrows.append(f["mrow"])
X = np.concatenate(Xs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es); d = np.concatenate(ds); act = np.concatenate(acts); mrow = np.concatenate(mrows)
u = np.full(len(X), bias, np.float32)
for (c, r, k), wt in spec: u += wt * X[:, fi(c, r, k)]
u = np.maximum(u, 0)
N = len(xb)
static = np.zeros(N, bool); moving = np.zeros(N, bool)
for i in range(3, N):
    if ep[i-3] == ep[i]:
        dx = np.diff(xb[i-3:i+1])
        static[i] = np.all(dx == 0); moving[i] = np.all(dx >= 5)
print(f"moving frames: U active {np.mean(u[moving & valid] > 0):.4f} (n={int((u[moving & valid] > 0).sum())}), mean when active {u[moving & valid & (u > 0)].mean():.3f}, max {u[moving & valid].max():.2f}")
print("  moving activations by x bin(100):", {int(k): int(n) for k, n in zip(*np.unique((xb[moving & valid & (u > 0)] // 100) * 100, return_counts=True))})
print(f"  moving & Mario seen in the air: active {np.mean(u[moving & valid & (mrow >= 0)] > 0):.4f}")
for name, ox in (("pipe1", 433), ("pipe2", 594), ("pipe3", 721), ("pipe4", 897), ("stairs2160", 2160), ("stairs2224", 2224), ("stairs2355", 2355), ("stairs2370", 2370), ("stairs2402", 2402)):
    m = static & valid & (np.abs(xb - ox) < 6)
    if m.sum() == 0: continue
    g = m & (mrow < 0); a = m & (mrow >= 0)
    print(f"{name}: static frames {m.sum()}, on ground {g.sum()}: U active {np.mean(u[g] > 0):.2f} mean-when-active {u[g & (u > 0)].mean() if (g & (u > 0)).any() else 0:.3f} max {u[g].max() if g.any() else 0:.2f} | native d mean {d[g].mean():+.2f} max {d[g].max():+.2f} | in air {a.sum()}: U active {np.mean(u[a] > 0) if a.any() else 0:.2f}")
    # longest run of consecutive active frames among ground-static frames
    idx = np.where(g)[0]; run = best = 0; prev = -10
    for i in idx:
        if u[i] > 0 and i == prev + 1: run += 1
        elif u[i] > 0: run = 1
        else: run = 0
        best = max(best, run); prev = i
    print(f"     longest run of consecutive U-active stuck frames: {best}")
