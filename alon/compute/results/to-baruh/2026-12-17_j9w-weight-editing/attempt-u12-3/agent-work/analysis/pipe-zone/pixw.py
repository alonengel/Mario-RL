"""Print picture windows for several decisions: python work/analysis/pipe-zone/pixw.py EP p1,p2,.. R0:R1 C0:C1
Sky (137) is printed as '.', other values as numbers."""
import sys

import numpy as np

from pz import NAMES, load_trace

e = int(sys.argv[1])
ps = [int(v) for v in sys.argv[2].split(",")]
r0, r1 = map(int, sys.argv[3].split(":"))
c0, c1 = map(int, sys.argv[4].split(":"))
t, _ = load_trace(0)
rows = np.flatnonzero(t["episode"] == e)
for p in ps:
    i = rows[p]
    pic = t["picture"][i].astype(int)
    print(f"--- ep {e} pos {p} x {t['x_before'][i]} act {NAMES[t['action'][i]]} Qmax {t['q'][i].max():.1f}")
    print("    " + "".join(f"{c:4d}" for c in range(c0, c1)))
    for r in range(r0, r1):
        print(f"{r:3d} " + "".join("   ." if v == 137 else f"{v:4d}" for v in pic[r, c0:c1]))
