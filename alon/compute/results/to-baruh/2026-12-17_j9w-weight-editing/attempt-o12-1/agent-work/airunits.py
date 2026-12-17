import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left


def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)


w = dict(np.load("base.npz"))
G, A, N = [], [], []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q0, H = head(w, F)
    x = t["x_before"]
    N.append(H[ok & (Q0.max(1) >= 40)])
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
            G.append(H[i])
        elif mr <= 65:
            A.append(H[i])
G, A, N = np.array(G), np.array(A), np.concatenate(N)
print("ground", len(G), "air", len(A), "normal(hiQ)", len(N))
fa, fg = (A > 0.5).mean(0), (G > 0.5).mean(0)
score = fa - fg
for u in np.argsort(-score)[:12]:
    print(f"u{u:3d} air: mean {A[:, u].mean():5.2f} frac>0.5 {fa[u]:.2f} | ground: mean {G[:, u].mean():5.2f} frac>0.5 {fg[u]:.2f} p95 {np.percentile(G[:, u], 95):5.2f} | normal: mean {N[:, u].mean():5.2f} frac>0.5 {(N[:, u] > 0.5).mean():.2f}"
          f" | W9 RA-RB {w['9.weight'][2, u] - w['9.weight'][3, u]:6.3f} RA-R {w['9.weight'][2, u] - w['9.weight'][1, u]:6.3f}")
