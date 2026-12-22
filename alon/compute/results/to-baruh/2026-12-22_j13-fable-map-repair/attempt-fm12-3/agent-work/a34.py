"""Show an episode segment by x range. usage: a34.py CALL EPISODE X0 X1"""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
call, epi, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t, r = load_trace(call)
idx = np.flatnonzero((t["episode"] == epi))
xs = t["x_before"][idx]
first = np.argmax(xs >= x0);
sel = [i for i in idx[first:] if t["x_before"][i] <= x1][:60]
for g in range(0, len(sel), 6):
    grp = sel[g:g + 6]
    print("   ".join(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d}  " for i in grp))
    print(show_side([t["picture"][i] for i in grp]))
    print("   ".join(f"{(ACT[t['action'][i]] + ('*' if t['random'][i] else '')):16s}" for i in grp))
    print()
