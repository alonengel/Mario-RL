"""Candidate release units on the frozen standing maps (motionless pictures with Mario standing): any activation is a
potential permanent block.  Lists the offending maps."""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/freeze.npz"); c3, mcol, mrow, maps = z["c3"].astype(np.float32), z["mcol"], z["mrow"], z["maps"]
def f(k, R, C): return c3[:, k, R, C]
units = {
 "LOW2 = 11@53+11@54+42@54 (theta 1.0)": (f(11, 5, 3) + f(11, 5, 4) + f(42, 5, 4), 1.0),
 "LOW2 theta 0.5": (f(11, 5, 3) + f(11, 5, 4) + f(42, 5, 4), 0.5),
 "LOW3 = LOW2 + 42@55 + 11@55 (theta 1.0)": (f(11, 5, 3) + f(11, 5, 4) + f(42, 5, 4) + f(42, 5, 5) + f(11, 5, 5), 1.0),
 "old HIGH = 61@23+20@24+8@23 (theta 0.5)": (f(61, 2, 3) + f(20, 2, 4) + f(8, 2, 3), 0.5),
 "HIGH2 = 61@23+20@24 (theta 0.5)": (f(61, 2, 3) + f(20, 2, 4), 0.5),
}
wall1 = np.array([(mcol[i] + 1 <= 15 and maps[i][mrow[i], mcol[i] + 1] == 1) for i in range(len(maps))])
print("frozen standing maps:", len(maps), "with wall directly ahead:", int(wall1.sum()))
show_n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for name, (pre, th) in units.items():
    act = np.maximum(pre - th, 0)
    m = act > 0
    print(f"\n{name}: active in {int(m.sum())} maps ({m.mean():.3f}); with wall ahead: {int((m & wall1).sum())}; by Mario col: {np.bincount(mcol[m], minlength=12)}; max {act.max():.2f}")
    order = np.argsort(-act)[:show_n]
    for i in order:
        if act[i] <= 0: break
        print(f"   activation {act[i]:.2f}  Mario ({mrow[i]},{mcol[i]}) wall ahead {bool(wall1[i])}")
        print(show(maps[i]))
