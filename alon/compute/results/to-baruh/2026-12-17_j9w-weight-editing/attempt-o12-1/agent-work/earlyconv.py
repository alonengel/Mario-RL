import numpy as np, sys
sys.path.insert(0, "work")
from common import *

Fe, Fo, Xo = [], [], []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    x = t["x_before"]
    Fe.append(F[ok & (x >= 110) & (x < 215)])
    Fo.append(F[ok & ((x >= 235) | (x < 60))])
    Xo.append(x[ok & ((x >= 235) | (x < 60))])
Fe, Fo, Xo = np.concatenate(Fe), np.concatenate(Fo), np.concatenate(Xo)
print("early states", len(Fe), "other states", len(Fo))
p10e = np.percentile(Fe, 10, axis=0)
p99o = np.percentile(Fo, 99, axis=0)
mxo = Fo.max(0)
gap = p10e - p99o
o = np.argsort(-gap)
for f in o[:15]:
    c, rr, cc = f // 49, (f % 49) // 7, f % 7
    worst = Xo[np.argmax(Fo[:, f])]
    print(f"feat {f:4d} (ch {c:2d}, row {rr}, col {cc}) early p10 {p10e[f]:6.3f} median {np.median(Fe[:, f]):6.3f} | other p99 {p99o[f]:6.3f} max {mxo[f]:6.3f} (at x={worst})")
