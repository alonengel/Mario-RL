"""Find conv features (channel, row, col) that respond to a gap far ahead but not to a near gap / flat ground."""
import numpy as np
z = np.load("<packet>/work/feats_000.npz")
idx, Fm = z["idx"], z["feats"]
t = np.load("<packet>/log/calls/000/trace.npz")
pic = t["picture"][idx]
def gap_left(p):
    g = (np.abs(p[75:84].astype(int) - 137) <= 2).all(0)
    cols = np.flatnonzero(g)
    return int(cols[0]) if cols.size else -1
gl = np.array([gap_left(p) for p in pic])
np.save("<packet>/work/gapleft_000.npy", gl)
far = (gl >= 62) & (gl <= 74)
near = (gl >= 44) & (gl <= 58)
flat = gl < 0
print("n far/near/flat:", far.sum(), near.sum(), flat.sum())
mf, mn, m0 = Fm[far].mean(0), Fm[near].mean(0), Fm[flat].mean(0)
p0 = (Fm[flat] > 0.1).mean(0)
sd = Fm.std(0) + 1e-3
score = (mf - np.maximum(mn, m0)) / sd
order = np.argsort(-score)
print("feature   ch r c   far   near  flat  frac_flat>0.1  score")
for f in order[:20]:
    ch, r, c = f // 49, (f % 49) // 7, f % 7
    print(f"{f:5d}   {ch:2d} {r} {c}  {mf[f]:5.2f} {mn[f]:5.2f} {m0[f]:5.2f}  {p0[f]:.3f}   {score[f]:.2f}")
