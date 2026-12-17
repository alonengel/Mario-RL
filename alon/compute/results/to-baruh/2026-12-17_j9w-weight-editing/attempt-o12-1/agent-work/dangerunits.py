import numpy as np, sys
sys.path.insert(0, "work")
from common import *

U = [322, 349, 432, 379, 367]
w = dict(np.load("base.npz"))
D, Nn = [], []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q, H = head(w, F)
    x = t["x_before"]
    mq = Q.max(1)
    S = H[:, U].sum(1)
    D.append(H[ok & (x >= 245) & (x <= 312) & (mq < 70) & (S < 5)])
    Nn.append(H[ok & (mq >= 90)])
D, Nn = np.concatenate(D), np.concatenate(Nn)
print("danger states (first Goomba, Q<70):", len(D), " normal states (Q>=90):", len(Nn))
fd, fn = (D > 1).mean(0), (Nn > 1).mean(0)
o = np.argsort(-(fd - fn))
for u in o[:12]:
    print(f"u{u:3d} danger: mean {D[:, u].mean():6.2f} frac>1 {fd[u]:.2f} | normal: mean {Nn[:, u].mean():6.2f} frac>1 {fn[u]:.2f} p99 {np.percentile(Nn[:, u], 99):6.2f}"
          f" | W9 RAB-RB {w['9.weight'][4, u] - w['9.weight'][3, u]:6.3f}")
