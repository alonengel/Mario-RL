"""Every step-2 greedy-left decision (non-random) with x >= XLO in calls 0-3: situation (feet row, ground/air, falling
into a pit), action, lead over the best non-left action, the replacement, and the pre-activations of chosen units.
Usage: python work/analysis/lateleft/ll08_late_left_rows.py [XLO=898] [XHI=1140] [units=37,379,...]"""
import sys
import numpy as np
from lllib import load, NAMES, LEFT, NONLEFT, left_lead

XLO = float(sys.argv[1]) if len(sys.argv) > 1 else 898
XHI = float(sys.argv[2]) if len(sys.argv) > 2 else 1140
units = [int(u) for u in sys.argv[3].split(",")] if len(sys.argv) > 3 else [37, 379, 397, 298, 510, 213, 227, 153, 70]
print(f"{'c':>1s} {'ep':>2s} {'step':>4s} {'x':>5s} {'dx':>3s} {'feet':>4s} g {'act':>5s} {'s2-g':>5s} {'lead':>5s} {'repl':>5s} {'qmax':>5s} | "
      + " ".join(f"{u:>6d}" for u in units))
n = 0
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, rows, pre, q2 = d["tr"], d["z"], d["rows"], d["pre"], d["q2"]
    x = tr["x_before"][rows]
    g = q2.argmax(1)
    sel = np.flatnonzero(np.isin(g, LEFT) & ~tr["random"][rows] & (x >= XLO) & (x < XHI))
    for p in sel:
        i = rows[p]
        q = q2[p]
        repl = NONLEFT[int(np.argmax(q[NONLEFT]))]
        gs = "G" if z["on_ground"][i] else ("A" if z["airborne"][i] else "?")
        n += 1
        print(f"{call:1d} {int(tr['episode'][i]):2d} {int(tr['step'][i]):4d} {int(x[p]):5d} {z['dx'][i]:3.0f} "
              f"{int(z['mario_row_bottom'][i]):4d} {gs} {NAMES[int(tr['action'][i])]:>5s} {NAMES[g[p]]:>5s} "
              f"{left_lead(q):5.2f} {NAMES[repl]:>5s} {q.max():5.0f} | " + " ".join(f"{pre[p, u]:6.1f}" for u in units))
print("rows:", n)
