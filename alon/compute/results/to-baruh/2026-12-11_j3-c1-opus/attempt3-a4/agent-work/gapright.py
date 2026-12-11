"""Tuning of conv features to the RIGHT edge of a gap (where ground resumes), to tell a 3-tile from a 2-tile gap."""
import numpy as np
z = np.load("<packet>/work/feats_000.npz"); idx, Fm = z["idx"], z["feats"]
t = np.load("<packet>/log/calls/000/trace.npz"); pic = t["picture"][idx]; x = t["x_before"][idx]
def edges(p):
    g = (np.abs(p[75:84].astype(int) - 137) <= 2).all(0)
    c = np.flatnonzero(g)
    if not c.size: return -1, -1
    run = np.split(c, np.flatnonzero(np.diff(c) > 1) + 1)[0]
    return int(run[0]), int(run[-1])
E = np.array([edges(p) for p in pic]); gl, gr = E[:, 0], E[:, 1]
np.save("<packet>/work/gapedges_000.npy", E)
# decisions where the left edge is in the (6,5) band and the right edge is fully visible (< 82)
band = (gl >= 52) & (gl <= 60) & (gr < 82)
p1 = band & (x < 1200); p2 = band & (x > 1200)
print("left edge 52-60: pit1 n", p1.sum(), "right edges", np.unique(gr[p1]).tolist(), "| pit2 n", p2.sum(), "right edges", np.unique(gr[p2]).tolist())
diff = (Fm[p2].mean(0) - Fm[p1].mean(0)) / (Fm.std(0) + 1e-3)
nog = gl < 0
for f in np.argsort(-diff)[:10]:
    print(f"c{f//49}({(f%49)//7},{f%7})  pit2 {Fm[p2,f].mean():.2f}  pit1 {Fm[p1,f].mean():.2f}  no-gap mean {Fm[nog,f].mean():.3f} max {Fm[nog,f].max():.2f}")
