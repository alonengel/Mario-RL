"""Ground-vs-air conv features for BOTH camera groups near pit 1, with the sprite band shifted per group."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from mario_y import mario_bottom
def fi(ch, r, c): return ch * 49 + r * 7 + c
rows = []
for call in ("001", "002"):
    z = np.load(f"<packet>/work/feats_{call}.npz"); idx, Fm = z["idx"], z["feats"]
    t = np.load(f"<packet>/log/calls/{call}/trace.npz")
    x = t["x_before"][idx]; pic = t["picture"][idx]
    gl = np.array([(lambda c: int(c[0]) if c.size else -1)(np.flatnonzero((np.abs(p[75:84].astype(int) - 137) <= 2).all(0))) for p in pic])
    k = gl + (x - 1000) / 3.05
    zone = (x >= 1000) & (x <= 1100) & (gl >= 0)
    for grp, (lo, hi, c0, c1) in {"73": (72, 75.5, 38, 45), "78": (77, 80, 43, 50)}.items():
        m = np.flatnonzero(zone & (k >= lo) & (k < hi))
        for i in m:
            b = mario_bottom(pic[i], c0, c1)
            rows.append((grp, b, Fm[i]))
grp = np.array([r[0] for r in rows]); b = np.array([r[1] for r in rows]); F = np.array([r[2] for r in rows])
for g in ("73", "78"):
    gr = (grp == g) & (b >= 70); ai = (grp == g) & (b >= 0) & (b <= 63)
    print(f"group {g}: ground {gr.sum()} air {ai.sum()}")
G = (b >= 70); A = (b >= 0) & (b <= 63)
# features that are ON on the ground in BOTH groups and ~0 in the air in BOTH groups
score = np.minimum(F[G & (grp == "73")].mean(0), F[G & (grp == "78")].mean(0)) - 2 * np.maximum(F[A & (grp == "73")].mean(0), F[A & (grp == "78")].mean(0))
for f in np.argsort(-score)[:10]:
    print(f"c{f//49}({(f%49)//7},{f%7}): ground73 {F[G&(grp=='73'),f].mean():.2f} ground78 {F[G&(grp=='78'),f].mean():.2f} | air73 {F[A&(grp=='73'),f].mean():.2f} air78 {F[A&(grp=='78'),f].mean():.2f} | air max {F[A,f].max():.2f}  ground p10 {np.percentile(F[G,f],10):.2f}")
