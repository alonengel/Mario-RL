"""Feasibility check (statistics only): do the conv features (input of Linear 7) see a Goomba walking in from behind
while Mario stands at a pipe base? Base rows of calls 000+001: Mario standing (G) within 3 px of 722 or 898.
Groups: NEAR = Goomba behind in [-24,-5]; FAR = behind in [-60,-24); NONE = no Goomba in [-80, +80].
Per feature: AUC(NEAR vs NONE), AUC(FAR vs NONE), AUC(NEAR vs FAR). Prints the best features with cell (row, col) and
channel, and their mean values. Nothing here changes weights."""
import numpy as np

from p3c import HERE, ROOT, auc, load_trace

F, BEH, AHD, X, GRP = [], [], [], [], []
for call in (0, 1):
    t, _ = load_trace(call)
    z = np.load(ROOT / f"work/cache/feat_{call:03d}.npz")
    rows, feat = z["rows"], z["feat"]
    L = np.load(HERE / f"loc_{call:03d}.npz")
    P = np.load(HERE / f"lab_{call:03d}.npz")
    x = t["x_before"][rows]
    off = L["gx"][rows] - x[:, None]
    beh = np.where(np.isfinite(off) & (off < 0), off, -np.inf).max(1)
    ahd = np.where(np.isfinite(off) & (off >= 0), off, np.inf).min(1)
    base = (P["phase"][rows] == 0) & ((np.abs(x - 722) <= 3) | (np.abs(x - 898) <= 3))
    F.append(feat[base].astype(np.float32))
    BEH.append(beh[base])
    AHD.append(ahd[base])
    X.append(x[base])
F = np.concatenate(F)
BEH, AHD, X = map(np.concatenate, (BEH, AHD, X))
near = (BEH >= -24) & (BEH <= -5)
far = (BEH >= -60) & (BEH < -24)
none = (BEH < -80) & (AHD > 80)
print(f"base rows {len(X)}: NEAR {near.sum()}  FAR {far.sum()}  NONE {none.sum()}")
act = np.flatnonzero((F[near | far | none] > 0).mean(0) > 0.02)
res = []
for f in act:
    res.append((auc(F[near, f], F[none, f]), auc(F[far, f], F[none, f]), auc(F[near, f], F[far, f]), f))
for k, name in ((0, "NEAR vs NONE"), (1, "FAR vs NONE"), (2, "NEAR vs FAR")):
    s = sorted(res, key=lambda r: -r[k])[:6]
    print(f"\n{name}: best features (c*49 + row*7 + col)")
    for r in s:
        f = r[3]
        c, rc = divmod(f, 49)
        print(f"  f{f:4d} ch{c:2d} cell({rc // 7},{rc % 7})  AUC near/none {r[0]:.2f} far/none {r[1]:.2f} near/far {r[2]:.2f}  "
              f"mean NEAR {F[near, f].mean():.3f} FAR {F[far, f].mean():.3f} NONE {F[none, f].mean():.3f}  frac>0 none {(F[none, f] > 0).mean():.2f}")
