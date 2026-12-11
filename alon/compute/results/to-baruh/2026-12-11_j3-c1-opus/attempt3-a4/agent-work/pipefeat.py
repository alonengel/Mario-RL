"""Conv features tuned to a pipe's left edge at picture cols 46-56 (1-4 tiles ahead), consistent over all 4 pipes."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from pipe import pipe_left
F, X, PL = [], [], []
for call in ("005", "006", "007", "009"):
    z = np.load(f"<packet>/work/feats_{call}.npz")
    t = np.load(f"<packet>/log/calls/{call}/trace.npz")
    idx = z["idx"]; x = t["x_before"][idx]
    m = np.flatnonzero(x < 1000)
    pics = t["picture"][idx[m]]
    F.append(z["feats"][m]); X.append(x[m]); PL.append(np.array([pipe_left(p) for p in pics]))
F = np.concatenate(F); X = np.concatenate(X); PL = np.concatenate(PL)
np.savez_compressed("<packet>/work/pipe_cache.npz", F=F, X=X, PL=PL)
zone = (PL >= 46) & (PL <= 56)
other = ~zone
pipes = {"p1": (380, 450), "p2": (530, 600), "p3": (650, 730), "p4": (830, 910)}
per = []
for name, (lo, hi) in pipes.items():
    a = zone & (X >= lo) & (X <= hi)
    per.append(F[a].mean(0))
    print(name, "zone decisions", a.sum())
per = np.array(per)
fo = (F[other] > 0.3).mean(0)
sc = per.min(0) - np.percentile(F[other], 95, axis=0) - fo
for f in np.argsort(-sc)[:10]:
    print(f"  c{f//49}({(f%49)//7},{f%7}): zone min over pipes {per[:,f].min():.2f} per pipe {np.round(per[:,f],2).tolist()} | other p95 {np.percentile(F[other,f],95):.2f} frac>0.3 {fo[f]:.3f}")
