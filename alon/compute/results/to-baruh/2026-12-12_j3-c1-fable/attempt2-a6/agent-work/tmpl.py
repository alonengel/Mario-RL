"""python tmpl.py CALL LO HI [rowmin] -> matched-filter test: template = mean conv features of frames with x in [LO,HI]"""
import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
F = zf["f"]; valid = zf["valid"]; x = t["x_before"]; ep = t["episode"]
on = valid & (x >= lo) & (x <= hi)
T = F[on].mean(0)
# keep only features that are reliably on in the zone (present in >= 70% of zone frames)
rel = (F[on] > 0.1).mean(0) >= 0.7
T = T * rel
print("zone", lo, hi, "n", on.sum(), "template nonzeros", int((T > 0).sum()), "norm", np.linalg.norm(T))
s = F @ T / (T @ T)
for b in range(lo - 70, hi + 71, 7):
    m = valid & (x >= b) & (x < b + 7)
    if m.any(): print(f"  x {b}-{b+6}: n {m.sum():3d} s mean {s[m].mean():.2f} min {s[m].min():.2f} max {s[m].max():.2f}")
far = valid & ((x < lo - 80) | (x > hi + 80))
order = np.argsort(-s * far)[:8]
print("largest responses elsewhere:", [(int(x[i]), int(ep[i]), round(float(s[i]), 2)) for i in order])
print("fraction of far frames with s>0.5:", np.mean(s[far] > 0.5), " >0.4:", np.mean(s[far] > 0.4), " >0.3:", np.mean(s[far] > 0.3))
