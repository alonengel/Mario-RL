"""Mean hidden activations (current network) of the alive units per motion class near pipe 3 (unique rows).
Also each unit's contribution to Q[R+A+B] - Q[best non-A] direction: W9[4,u] - W9[nonA*,u] is state dependent, so we
print W9[4,u]-W9[0,u] (vs noop) and W9[4,u]-W9[3,u] (vs R+B)."""
import numpy as np

from common import HAS_A, ME, NETS, load_call, load_net, pre

w2 = load_net(NETS[2])
W9 = w2["9.weight"]
Z, X, H, C, P, K, S, EPS = [], [], [], [], [], [], [], []
for c in (0, 1, 2):
    d = load_call(c)
    cl = np.load(ME / f"classes{c:03d}.npz")
    tr = np.load(ME / f"track{c:03d}.npz")
    x = d["x_before"]
    sel = (x >= 600) & (x <= 760) & ~cl["dup"] & d["exact"]
    idx = np.flatnonzero(sel)
    Z.append(pre(w2, d["feat"][idx]))
    X.append(x[idx]); H.append(tr["height"][idx]); C.append(cl["cls"][idx]); P.append(cl["prevA"][idx])
    K.append(np.full(len(idx), c)); S.append(d["step"][idx]); EPS.append(d["episode"][idx])
Z = np.concatenate(Z); X = np.concatenate(X); H = np.concatenate(H); C = np.concatenate(C); P = np.concatenate(P)
K = np.concatenate(K); S = np.concatenate(S); EPS = np.concatenate(EPS)
Hh = np.maximum(Z, 0)
# static face: x==722 ground and previous 3 rows also x==722 (same episode)
static = np.zeros(len(X), bool)
landface = np.zeros(len(X), bool)
for i in range(len(X)):
    if X[i] == 722 and C[i].startswith(("GND", "LAND")):
        prev = [j for j in range(i - 3, i) if j >= 0 and K[j] == K[i] and EPS[j] == EPS[i] and S[j] == S[i] - (i - j)]
        if len(prev) == 3 and all(X[j] == 722 for j in prev):
            static[i] = True
        elif len(prev) >= 1 and X[prev[-1]] < 722:
            landface[i] = True
groups = {
    "FALLlo": (C == "FALL") & (H <= 30) & (X >= 655) & (X <= 715),
    "LANDH": (C == "LANDH") & (X >= 675) & (X <= 715),
    "LANDF": (C == "LANDF") & (X >= 655) & (X <= 715),
    "RISE1": (C == "RISE1") & (X >= 655) & (X <= 715),
    "RISE2": (C == "RISE2") & (X >= 655) & (X <= 715),
    "FACEarr": landface,
    "FACEst": static,
}
for g, m in groups.items():
    print(f"{g:8s} n={m.sum()}")
alive = np.flatnonzero((Hh > 0).mean(0) > 0.02)
print("unit  " + " ".join(f"{g:>8s}" for g in groups) + "   W9[4]-W9[0]  W9[4]-W9[3]")
for u in alive:
    vals = [Hh[m, u].mean() if m.sum() else np.nan for m in groups.values()]
    print(f"{u:4d}  " + " ".join(f"{v:8.2f}" for v in vals) + f"   {W9[4, u] - W9[0, u]:+.3f}       {W9[4, u] - W9[3, u]:+.3f}")
np.savez(ME / "unitclass.npz", Z=Z, X=X, H=H, C=C, P=P, K=K, S=S, EPS=EPS, static=static, landface=landface)
