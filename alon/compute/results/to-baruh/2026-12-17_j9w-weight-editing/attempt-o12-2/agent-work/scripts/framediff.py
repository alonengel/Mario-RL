"""Print consecutive-picture differences for an episode window: python framediff.py CALLDIR EP K0 K1"""
import sys

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, e, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t = np.load(f"{d}/trace.npz")
rows = np.flatnonzero(t["episode"] == e)
for k in range(k0, k1):
    i = rows[k]
    p, pp = t["picture"][i].astype(int), t["picture"][i - 1].astype(int)
    df = np.abs(p - pp)
    ys, xs = np.nonzero(df > 20)
    box = f"rows {ys.min()}-{ys.max()} cols {xs.min()}-{xs.max()}" if len(ys) else "-"
    print(f"k{k} step {t['step'][i]} x {t['x_before'][i]} act {S[t['action'][i]]}{'*' if t['random'][i] else ''} "
          f"prev act {S[t['action'][i - 1]]}  changed px(>20): {int((df > 20).sum())}  {box}  Qmax {t['q'][i].max():.2f}")
