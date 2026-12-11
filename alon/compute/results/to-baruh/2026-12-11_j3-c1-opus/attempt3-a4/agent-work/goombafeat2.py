"""Goomba-distance conv features, measured only where there are no pipes or gaps in view."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from goomba import nearest_goomba
F_all, G_all, X_all = [], [], []
for call in ("000", "001", "002"):
    z = np.load(f"<packet>/work/feats_{call}.npz"); idx, Fm = z["idx"], z["feats"]
    t = np.load(f"<packet>/log/calls/{call}/trace.npz"); pic = t["picture"][idx]; x = t["x_before"][idx]
    gl = np.array([(lambda c: int(c[0]) if c.size else -1)(np.flatnonzero((np.abs(p[75:84].astype(int) - 137) <= 2).all(0))) for p in pic])
    ok = (gl < 0) & (((x >= 1440) & (x <= 1620)) | ((x >= 1700) & (x <= 2100)) | ((x >= 150) & (x <= 330)))
    gc = np.array([nearest_goomba(p, 44) for p in pic])
    F_all.append(Fm[ok]); G_all.append(gc[ok]); X_all.append(x[ok])
F = np.concatenate(F_all); G = np.concatenate(G_all); X = np.concatenate(X_all)
none = G < 0
print("decisions:", len(G), " with goomba:", (~none).sum())
bands = [(44, 50), (50, 56), (56, 62), (62, 68), (68, 74), (74, 84)]
means = {b: F[(G >= b[0]) & (G < b[1])].mean(0) for b in bands}
m0 = F[none].mean(0); mx0 = F[none].max(0)
for b in bands:
    others = np.max([means[o] for o in bands if o != b], axis=0)
    sc = (means[b] - np.maximum(others, m0)) / (F.std(0) + 1e-3)
    o = np.argsort(-sc)[:5]
    print(f"goomba cols {b[0]}-{b[1]-1} n={((G >= b[0]) & (G < b[1])).sum()}: " + "  ".join(
        f"c{f//49}({(f%49)//7},{f%7}) {means[b][f]:.2f}/oth {others[f]:.2f}/none {m0[f]:.2f}(max {mx0[f]:.2f})" for f in o))
