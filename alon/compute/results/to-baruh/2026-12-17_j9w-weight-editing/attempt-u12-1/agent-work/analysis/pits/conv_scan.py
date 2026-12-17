"""Conv-level view of the pits: which of the 3136 conv features (input of Linear 7: channel c, grid cell (r, col))
respond to the pit gap at a given distance, and are silent elsewhere.
Rows: all valid rows of both calls (4 recorded pictures). Target sets: Mario at ground level (feet 70-74) with
d = last standing x - x in a band (both pits pooled), and the same band in the air. Non-target: rows whose camera
window does not contain any pit gap (pit left edge > camera + 256 or pit right edge < camera) .
For each feature: mean in target bands, max / p99.9 over non-target rows, and the share of target rows above that.
Writes conv_feats.npz (features of the rows in the pit zones and summary statistics). Usage: python conv_scan.py"""
import numpy as np
from pitlib import load, valid_rows, obs_for, features, base, HERE, PIT1, PIT2

w = base()
F_all, X, RB, CAM, CALL, ROW = [], [], [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    rows = valid_rows(tr)
    F = features(w, obs_for(tr, rows)).astype(np.float32)
    F_all.append(F)
    X.append(tr["x_before"][rows])
    RB.append(z["mario_row_bottom"][rows])
    CAM.append(z["camera_x"][rows])
    CALL.append(np.full(len(rows), call))
    ROW.append(rows)
F = np.concatenate(F_all)
X, RB, CAM, CALL, ROW = (np.concatenate(a) for a in (X, RB, CAM, CALL, ROW))
gl = (RB >= 70) & (RB <= 74)
air = (RB >= 0) & (RB <= 69)
d = np.where(X < 1240, 1100 - X, 1372 - X)
pitvis = np.zeros(len(X), bool)
for L, R in (PIT1, PIT2):
    pitvis |= (L < CAM + 256) & (R > CAM)
non = ~pitvis
print("rows", len(X), "non-target (no pit on screen)", non.sum())
mx = F[non].max(0)
p999 = np.percentile(F[non], 99.9, axis=0)
bands = [(0, 24), (24, 48), (48, 72), (72, 96), (96, 120)]
best = {}
for lo, hi in bands:
    tg = gl & (d >= lo) & (d < hi) & pitvis
    ta = air & (d >= lo) & (d < hi) & pitvis
    fr_g = (F[tg] > mx).mean(0)
    fr_a = (F[ta] > mx).mean(0) if ta.sum() else np.zeros(F.shape[1])
    o = np.argsort(-fr_g)[:8]
    print(f"\nground d [{lo},{hi}) rows {tg.sum()}, air rows {ta.sum()}: features whose value exceeds the non-target max")
    for f in o:
        c, rem = divmod(f, 49)
        r, col = divmod(rem, 7)
        print(f"  feat {f:4d} (ch {c:2d}, cell {r},{col}): ground frac>max {fr_g[f]:.2f} mean {F[tg, f].mean():.3f} | air frac>max "
              f"{fr_a[f]:.2f} mean {F[ta, f].mean():.3f} | non max {mx[f]:.3f} p99.9 {p999[f]:.3f} mean {F[non, f].mean():.3f}")
    best[(lo, hi)] = o
np.savez(HERE / "conv_feats.npz", X=X, RB=RB, CAM=CAM, CALL=CALL, ROW=ROW, d=d, pitvis=pitvis, nonmax=mx, nonp999=p999)
