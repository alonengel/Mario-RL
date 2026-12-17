"""Top-N rows (calls 0-3) of a unit's pre-activation inside an x window, with situation.
Usage: python work/analysis/lateleft/ll15_top_rows.py U XLO XHI [N=12]"""
import sys
import numpy as np
from lllib import load, NAMES

u, xlo, xhi = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 12
res = []
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, rows = d["tr"], d["z"], d["rows"]
    x = tr["x_before"][rows]
    m = np.flatnonzero((x >= xlo) & (x < xhi))
    for p in m:
        i = rows[p]
        res.append((d["pre"][p, u], call, int(tr["episode"][i]), int(tr["step"][i]), int(x[p]),
                    int(z["mario_row_bottom"][i]), NAMES[int(np.argmax(d["q2"][p]))], bool(z["airborne"][i])))
res.sort(key=lambda t: -t[0])
for t in res[:N]:
    print(f"{t[0]:6.1f}  c{t[1]}:{t[2]}:{t[3]}  x {t[4]}  feet {t[5]}  s2-greedy {t[6]}  air {t[7]}")
