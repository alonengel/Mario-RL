"""Find conv features tuned to a goomba at a given distance (nearest dark ground sprite right of Mario)."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from goomba import nearest_goomba
call = sys.argv[1] if len(sys.argv) > 1 else "000"
z = np.load(f"<packet>/work/feats_{call}.npz"); idx, Fm = z["idx"], z["feats"]
t = np.load(f"<packet>/log/calls/{call}/trace.npz")
pic = t["picture"][idx]; x = t["x_before"][idx]
gl = np.array([(lambda c: int(c[0]) if c.size else -1)(np.flatnonzero((np.abs(p[75:84].astype(int) - 137) <= 2).all(0))) for p in pic])
gc = np.array([nearest_goomba(p, 44) for p in pic])
np.save(f"<packet>/work/goomba_{call}.npy", gc)
nog = gl < 0
bands = [(44, 52), (52, 60), (60, 68), (68, 76), (76, 84)]
none = nog & (gc < 0)
print("decisions without gap:", nog.sum(), " with goomba:", (nog & (gc >= 0)).sum(), " none:", none.sum())
m0 = Fm[none].mean(0); p0 = (Fm[none] > 0.2).mean(0)
for lo, hi in bands:
    m = nog & (gc >= lo) & (gc < hi)
    mb = Fm[m].mean(0)
    others = np.max([Fm[nog & (gc >= l2) & (gc < h2)].mean(0) for l2, h2 in bands if (l2, h2) != (lo, hi)], axis=0)
    score = (mb - np.maximum(others, m0)) / (Fm.std(0) + 1e-3)
    o = np.argsort(-score)[:6]
    print(f"goomba at cols {lo}-{hi-1} (n={m.sum()}):",
          "  ".join(f"c{f//49}({(f%49)//7},{f%7}) {mb[f]:.2f}/oth {others[f]:.2f}/none {m0[f]:.2f}" for f in o))
