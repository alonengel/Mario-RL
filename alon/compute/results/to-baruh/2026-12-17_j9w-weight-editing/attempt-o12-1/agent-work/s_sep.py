import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left


def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)


U = [322, 349, 432, 379, 367]
w = dict(np.load("base.npz"))
G, A64, A56, Ahi, Nrm = [], [], [], [], []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Z = F @ w["7.weight"].T + w["7.bias"]
    S = Z[:, U].sum(1)
    Q0 = np.maximum(Z, 0) @ w["9.weight"].T + w["9.bias"]
    x = t["x_before"]
    Nrm.append(S[ok & (Q0.max(1) >= 15)])
    sel = ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30)
    for i in np.flatnonzero(sel):
        p = t["picture"][i]
        pl = pipe_left(p)
        if pl is None or pl < 10:
            continue
        mr = mario_low(p, pl - 7, pl - 2)
        if mr is None:
            continue
        if mr >= 68:
            G.append(S[i])
        elif mr >= 64:
            A64.append(S[i])
        elif mr >= 56:
            A56.append(S[i])
        else:
            Ahi.append(S[i])
Nrm = np.concatenate(Nrm)
for nm, v in (("ground", G), ("air 64-68", A64), ("air 56-64", A56), ("air <56", Ahi), ("normal hiQ (sum of pre-activations)", Nrm)):
    v = np.array(v)
    print(f"{nm:36s} n={len(v):5d} pct 5/25/50/75/95 = {np.percentile(v, [5, 25, 50, 75, 95]).round(1)}")
