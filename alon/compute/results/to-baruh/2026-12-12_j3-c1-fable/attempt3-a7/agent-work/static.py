import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]
Xs, st_, mv_ = [], [], []
for call in calls:
    t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz")
    X = f["feats"].astype(np.float32); ep, xb = t["episode"], t["x_before"]; valid = f["valid"]
    N = len(ep)
    static = np.zeros(N, bool); moving = np.zeros(N, bool)
    for i in range(4, N):
        if ep[i-4] != ep[i]: continue
        dx = np.diff(xb[i-4:i+1])
        if np.all(dx == 0): static[i] = True
        if np.all(dx >= 5): moving[i] = True
    Xs.append(X); st_.append(static & valid); mv_.append(moving & valid)
X = np.concatenate(Xs); static = np.concatenate(st_); moving = np.concatenate(mv_)
print("static frames", static.sum(), "moving frames", moving.sum())
Xc = X.reshape(-1, 64, 7, 7)
print("per-channel pooled over all positions: mean static vs moving, and overlap (min moving, q01 moving, q99 static, max static)")
rows = []
for c in range(64):
    ps = Xc[static, c].sum((1, 2)); pm = Xc[moving, c].sum((1, 2))
    rows.append((c, ps.mean(), pm.mean(), pm.min(), np.quantile(pm, 0.01), np.quantile(ps, 0.99), ps.max()))
for r in sorted(rows, key=lambda r: -(r[4] - r[5]))[:12]:
    print("  ch%2d static mean %6.2f moving mean %6.2f | moving min %5.2f q01 %5.2f | static q99 %5.2f max %5.2f" % r)
print("per-row-6 pooled:")
rows = []
for c in range(64):
    ps = Xc[static, c, 6].sum(1); pm = Xc[moving, c, 6].sum(1)
    rows.append((c, ps.mean(), pm.mean(), pm.min(), np.quantile(pm, 0.01), np.quantile(ps, 0.99), ps.max()))
for r in sorted(rows, key=lambda r: -(r[4] - r[5]))[:12]:
    print("  ch%2d static mean %6.2f moving mean %6.2f | moving min %5.2f q01 %5.2f | static q99 %5.2f max %5.2f" % r)
np.save("work/static_mask.npy", static)
