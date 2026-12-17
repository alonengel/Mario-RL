"""Unit values (exact hidden) at chosen call-001 rows: python s18_rows_units.py EP:POS[,POS...] ... [--units a,b,c]"""
import sys

import numpy as np

from p3c import HERE, SHORT, load_trace, exact_hidden

args = [a for a in sys.argv[1:] if not a.startswith("--")]
U = [322, 379, 349, 367, 463, 153, 189, 447, 429, 227, 15, 230, 20, 102, 93]
if "--units" in sys.argv:
    U = [int(u) for u in sys.argv[sys.argv.index("--units") + 1].split(",")]
    args = [a for a in args if a != sys.argv[sys.argv.index("--units") + 1]]
t, _ = load_trace(1)
rows, h, q = exact_hidden(1)
j_of = {r: j for j, r in enumerate(rows)}
P = np.load(HERE / "lab_001.npz")
print("ep  pos    x  act ph  f   " + " ".join(f"{u:>5d}" for u in U))
for a in args:
    e, ps = a.split(":")
    r = np.flatnonzero(t["episode"] == int(e))
    for p in ps.split(","):
        i = r[int(p)]
        hh = h[j_of[i]]
        print(f"{int(e):2d} {int(p):4d} {t['x_before'][i]:4d} {SHORT[t['action'][i]]:>4s} {'GUDA?'[P['phase'][i]]} {P['f'][i]:2d}   " + " ".join(f"{hh[u]:5.1f}" for u in U))
