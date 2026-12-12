"""Evaluate a hand-specified candidate unit ReLU(sum w_i * feat_i + b) on all stored frames."""
import sys, json
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
spec = json.loads(sys.argv[1]); bias = float(sys.argv[2]); calls = [int(c) for c in sys.argv[3].split(",")]
def fi(ch, row, col): return ch * 49 + row * 7 + col
Xs, xs, vs, es, pls, prs = [], [], [], [], [], []
for call in calls:
    f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz")
    Xs.append(f["feats"].astype(np.float32)); xs.append(t["x_before"]); vs.append(f["valid"]); es.append(t["episode"] + 100 * call); pls.append(p["pl"]); prs.append(p["pr"])
X = np.concatenate(Xs); xb = np.concatenate(xs); valid = np.concatenate(vs); ep = np.concatenate(es); pl = np.concatenate(pls); pr = np.concatenate(prs)
u = np.full(len(X), bias, np.float32)
for (c, r, k), wt in spec: u += wt * X[:, fi(c, r, k)]
u = np.maximum(u, 0)
N = len(xb); static = np.zeros(N, bool)
for i in range(2, N):
    if ep[i-2] == ep[i] and xb[i] == xb[i-1] == xb[i-2]: static[i] = True
nop = valid & (pl < 0)
print(f"active on {np.mean(u[valid] > 0):.4f} of frames; no-pit frames: {np.mean(u[nop] > 0):.4f} (n={int((u[nop] > 0).sum())}), max {u[nop].max():.1f}; of these static: {int((u[nop & static] > 0).sum())}")
b = (xb[nop & (u > 0)] // 20) * 20
print("no-pit activations by x bin:", {int(k): int(n) for k, n in zip(*np.unique(b, return_counts=True))})
for name, lo, hi in (("after pit1", 1100, 1240), ("after pit2", 1380, 1530)):
    print("==", name)
    for R in range(44, 10, -1):
        m = valid & (xb >= lo) & (xb < hi) & (pr + 1 == R) & (pl >= 0)
        if m.sum() == 0: continue
        print(f"  R {R:2d} n {m.sum():3d} x~{xb[m].mean():5.0f}: mean {u[m].mean():6.1f} min {u[m].min():6.1f} max {u[m].max():6.1f}")
