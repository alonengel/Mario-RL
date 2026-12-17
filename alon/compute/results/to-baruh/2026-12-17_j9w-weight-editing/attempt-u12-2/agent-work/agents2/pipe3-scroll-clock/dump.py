"""dump.py CALL EP [XMIN XMAX]: per-decision table of one episode (pipe region by default).
Columns: step, x, dx to next, recorded action (* random), height (px, tracker), cam, screen x, scroll in stack
(oldest->newest px), S3, f2392, z349, h177 (current net), current-net greedy, Q[R+A+B]-Q[R+B] (current), maxQ."""
import sys

import numpy as np

from common import ME, SHORT, load_call

c, EPS = int(sys.argv[1]), [int(v) for v in sys.argv[2].split(",")]
xmin = int(sys.argv[3]) if len(sys.argv) > 3 else 560
xmax = int(sys.argv[4]) if len(sys.argv) > 4 else 960
smin = int(sys.argv[5]) if len(sys.argv) > 5 else 0
smax = int(sys.argv[6]) if len(sys.argv) > 6 else 99999
d = load_call(c, feat=False)
T = np.load(ME / f"table_{c:03d}.npz")
ep, st, x, act, rnd = d["episode"], d["step"], d["x_before"], d["action"], d["random"]
qc, zc, hc = T["qc"], T["zc"], T["hc"]
for e in EPS:
    rows = np.flatnonzero(ep == e)
    print(f"call {c} ep {e}")
    print(" step    x  dx  act    hgt   cam   sx  scr   S3  f2392  z349  h177 | cur  RAB-RB  maxQ")
    for k, i in enumerate(rows):
        if not (xmin <= x[i] <= xmax) or not (smin <= st[i] <= smax):
            continue
        dx = x[rows[k + 1]] - x[i] if k + 1 < len(rows) else 0
        g = qc[i].argmax()
        print(f"{st[i]:5d} {x[i]:4d} {dx:3d} {SHORT[act[i]]:4s}{'*' if rnd[i] else ' '} {T['height'][i]:5.0f} "
              f"{T['cam'][i]:5.0f} {x[i] - T['cam'][i]:4.0f} {T['scroll'][i]:4.0f} {T['S3'][i]:5.1f} {T['f2392'][i]:5.1f} "
              f"{zc[i, 349]:5.1f} {hc[i, 177]:5.1f} | {SHORT[g]:4s} {qc[i, 4] - qc[i, 3]:6.2f} {qc[i].max():6.1f}")
