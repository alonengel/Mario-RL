"""Conv features sharply tuned to Mario's x around the goombas at ~1500 and silent elsewhere in the level."""
import numpy as np
F, X = [], []
for call in ("001", "002", "003"):
    z = np.load(f"<packet>/work/feats_{call}.npz"); idx, Fm = z["idx"], z["feats"]
    t = np.load(f"<packet>/log/calls/{call}/trace.npz")
    F.append(Fm); X.append(t["x_before"][idx])
F = np.concatenate(F); X = np.concatenate(X)
zones = {"wait 1450-1474": (1450, 1474), "go 1476-1490": (1476, 1490)}
outside = (X < 1420) | (X > 1530)
for name, (lo, hi) in zones.items():
    m = (X >= lo) & (X <= hi)
    other_near = ((X >= 1420) & (X <= 1530)) & ~m
    sc = F[m].mean(0) - 3 * F[outside].max(0).clip(0) * 0 - np.maximum(F[other_near].mean(0), 0)
    # require silence outside: 99.9th percentile outside small
    q = np.percentile(F[outside], 99.9, axis=0)
    good = q < 0.15
    sc = np.where(good, sc, -9)
    o = np.argsort(-sc)[:8]
    print(name, "n", m.sum())
    for f in o:
        print(f"   c{f//49}({(f%49)//7},{f%7}): in-zone mean {F[m,f].mean():.2f} p10 {np.percentile(F[m,f],10):.2f} | nearby-other {F[other_near,f].mean():.2f} | outside p99.9 {q[f]:.3f} max {F[outside,f].max():.2f}")
