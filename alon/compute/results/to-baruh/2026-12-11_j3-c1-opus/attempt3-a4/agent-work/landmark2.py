"""Conv features tuned to a band of Mario x and silent elsewhere in the level (for a 'go' zone)."""
import sys, numpy as np
lo, hi = int(sys.argv[1]), int(sys.argv[2])
F, X = [], []
for call in ("001", "002", "003", "005"):
    z = np.load(f"<packet>/work/feats_{call}.npz")
    t = np.load(f"<packet>/log/calls/{call}/trace.npz")
    F.append(z["feats"]); X.append(t["x_before"][z["idx"]])
F = np.concatenate(F); X = np.concatenate(X)
zone = (X >= lo) & (X <= hi)
near = ((X >= lo - 60) & (X < lo - 7)) | ((X > hi + 7) & (X <= hi + 60))
outside = (X < lo - 60) | (X > hi + 60)
q = np.percentile(F[outside], 99.9, axis=0)
sc = np.where(q < 0.1, F[zone].mean(0) - F[near].mean(0), -9)
print(f"zone x[{lo},{hi}] n={zone.sum()}  near n={near.sum()}")
for f in np.argsort(-sc)[:10]:
    print(f"  c{f//49}({(f%49)//7},{f%7}): zone mean {F[zone,f].mean():.2f} p10 {np.percentile(F[zone,f],10):.2f} | near mean {F[near,f].mean():.2f} | outside p99.9 {q[f]:.3f} max {F[outside,f].max():.2f}")
