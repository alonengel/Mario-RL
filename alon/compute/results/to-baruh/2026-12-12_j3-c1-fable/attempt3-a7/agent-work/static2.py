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
Xc = X.reshape(-1, 64, 7, 7)
def report(P, names, title, n=12):
    ps, pm = P[static], P[moving]
    gap_m = np.quantile(pm, 0.02, axis=0) - np.quantile(ps, 0.98, axis=0)   # moving > static
    gap_s = np.quantile(ps, 0.02, axis=0) - np.quantile(pm, 0.98, axis=0)   # static > moving
    print("==", title, "(moving high)")
    for i in np.argsort(-gap_m)[:n]:
        print(f"  {names[i]}: static mean {ps[:, i].mean():.2f} q98 {np.quantile(ps[:, i], .98):.2f} max {ps[:, i].max():.2f} | moving mean {pm[:, i].mean():.2f} q02 {np.quantile(pm[:, i], .02):.2f} min {pm[:, i].min():.2f}")
    print("==", title, "(static high)")
    for i in np.argsort(-gap_s)[:n]:
        print(f"  {names[i]}: static mean {ps[:, i].mean():.2f} q02 {np.quantile(ps[:, i], .02):.2f} min {ps[:, i].min():.2f} | moving mean {pm[:, i].mean():.2f} q98 {np.quantile(pm[:, i], .98):.2f} max {pm[:, i].max():.2f}")
report(Xc.sum((2, 3)), [f"ch{c} all" for c in range(64)], "pooled over all positions")
report(Xc[:, :, 6].sum(2), [f"ch{c} row6" for c in range(64)], "pooled over bottom row")
report(Xc[:, :, 5:].sum((2, 3)), [f"ch{c} rows5-6" for c in range(64)], "pooled rows 5-6")
