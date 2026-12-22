"""Compare a few hand weightings of the low release unit: fraction of states with pre-activation above theta, by column/situation."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/pool4.npz"); c3, rows, mc, gr, S = z["c3"].astype(np.float32), z["rows"], z["mc"], z["gr"], z["S"]
fz = np.load("work/freeze.npz"); f3, fcol, frow, fmaps = fz["c3"].astype(np.float32), fz["mcol"], fz["mrow"], fz["maps"]
fwall = np.array([(fcol[i] + 1 <= 15 and fmaps[i][frow[i], fcol[i] + 1] == 1) for i in range(len(fmaps))])
r0, r1, r2, r3 = rows.T
ok = (rows >= 0).all(1)
def pre_of(c, wts):
    return sum(wt * c[:, k, R, C] for (k, R, C), wt in wts.items())
designs = {
 "old: 11@53 + 42@54, th .5": ({(11, 5, 3): 1, (42, 5, 4): 1}, 0.5),
 "A: 11@53 + 11@54 + 42@54, th 1.0": ({(11, 5, 3): 1, (11, 5, 4): 1, (42, 5, 4): 1}, 1.0),
 "B: 11@53 + 11@54 + .5*42@54, th .7": ({(11, 5, 3): 1, (11, 5, 4): 1, (42, 5, 4): .5}, 0.7),
 "C: 11@53 + 11@54 + .5*42@54, th .5": ({(11, 5, 3): 1, (11, 5, 4): 1, (42, 5, 4): .5}, 0.5),
 "D: 11@53 + 11@54, th .4": ({(11, 5, 3): 1, (11, 5, 4): 1}, 0.4),
 "E: 11@53 + 11@54 + .5*42@54 + .5*42@55 + 11@55, th .7": ({(11, 5, 3): 1, (11, 5, 4): 1, (42, 5, 4): .5, (42, 5, 5): .5, (11, 5, 5): 1}, 0.7),
}
cols = (7, 8, 9)
classes = []
for c in cols:
    cc = ok & (mc == c)
    classes += [(f"c{c} stand", cc & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & (r0 == 10)), (f"c{c} rise", cc & (r2 > r3)), (f"c{c} fall8", cc & (r2 < r3) & (r3 == 8)),
                (f"c{c} fall9", cc & (r2 < r3) & (r3 == 9)), (f"c{c} touch", cc & (r2 < r3) & (r3 == 10) & gr), (f"c{c} L2", cc & gr & (r3 == 10) & (r2 == 10) & (r1 < 10))]
classes.append(("c10+ fall9/touch", ok & (mc >= 10) & (r2 < r3) & (r3 >= 9)))
classes.append(("c<=6 fall9/touch", ok & (mc <= 6) & (r2 < r3) & (r3 >= 9)))
classes.append(("c<=6 stand", ok & (mc <= 6) & gr & (r3 == 10) & (r2 == 10) & (r1 == 10) & (r0 == 10)))
print(f"{'design':56s} " + " ".join(f"{n[:9]:>9s}" for n, _ in classes) + "  frozen-standing: active/wall-ahead/max")
for name, (wts, th) in designs.items():
    p = pre_of(c3, wts); a = np.maximum(p - th, 0)
    fa = np.maximum(pre_of(f3, wts) - th, 0)
    print(f"{name:56s} " + " ".join(f"{np.mean(a[m] > 0):9.2f}" for _, m in classes) + f"  {int((fa > 0).sum())}/{int(((fa > 0) & fwall).sum())}/{fa.max():.2f}")
    print(f"{'   mean activation':56s} " + " ".join(f"{a[m].mean():9.2f}" for _, m in classes))
