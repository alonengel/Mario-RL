"""u153 levels: target rows (jump cut right after a fresh press in front of a tall pipe) vs. other rows."""
import numpy as np
import evalx as E
from syn_common import NAMES, HAS_A

h153 = E.H[:, 153]
print("u153 percentiles over active rows (h>0.5):", np.round(np.percentile(h153[h153 > 0.5], [50, 75, 90, 95, 99]), 1))
for lo, hi in ((0.5, 6), (6, 10), (10, 12), (12, 14), (14, 16), (16, 18), (18, 40)):
    s = (h153 >= lo) & (h153 < hi)
    xs = E.x[s]
    bins = np.histogram(xs, bins=[0, 200, 300, 400, 560, 640, 700, 760, 840, 900, 1000, 3000])[0]
    print(f"  h153 in [{lo},{hi}): n={s.sum():4d}  phases G/U/D {np.sum(E.ph[s]==0)}/{np.sum(E.ph[s]==1)}/{np.sum(E.ph[s]==2)}  "
          f"x-bins[0,200,300,400,560,640,700,760,840,900,1000,+]: {bins.tolist()}")
# rows with h153 >= 12: list them with phase, action, prevA, and whether RAB is argmax
s = np.flatnonzero(h153 >= 12)
print("\nrows with h153>=12:", len(s))
for i in s:
    print(f"  e{E.ep[i]:2d} x{E.x[i]:5d} ph{'GUDA?'[E.ph[i]]} h153 {h153[i]:5.1f} Qmax {E.QMAX[i]:6.1f} argmax {NAMES[E.A0[i]]:6s} prevA {int(E.prevA[i])} "
          f"Qmax-QRAB {E.QMAX[i]-E.Q0[i,4]:5.2f}")
