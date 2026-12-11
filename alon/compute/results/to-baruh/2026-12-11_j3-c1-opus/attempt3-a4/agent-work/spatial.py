"""For chosen units: mean pre-activation input per 7x7 conv cell (summed over channels) on decisions where the unit is active."""
import sys, numpy as np
W = dict(np.load("<packet>/base.npz"))
W7, b7 = W["7.weight"], W["7.bias"]
z = np.load("<packet>/work/feats_000.npz")
idx, Fm = z["idx"], z["feats"]
t = np.load("<packet>/log/calls/000/trace.npz")
x = t["x_before"][idx]
units = [int(u) for u in sys.argv[1].split(",")]
xlo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
xhi = int(sys.argv[3]) if len(sys.argv) > 3 else 99999
np.set_printoptions(precision=2, suppress=True, linewidth=200)
for u in units:
    pre = Fm @ W7[u] + b7[u]
    sel = (pre > 0) & (x >= xlo) & (x <= xhi)
    contrib = (Fm[sel] * W7[u]).reshape(-1, 64, 7, 7).sum(1).mean(0)
    print(f"unit {u}: bias {b7[u]:+.2f}, active on {sel.sum()} decisions in x[{xlo},{xhi}], mean pre {pre[sel].mean():.2f}")
    print(contrib)
    w = W7[u].reshape(64, 7, 7)
    print("  weight mass per cell (sum |w|):")
    print(np.abs(w).sum(0))
