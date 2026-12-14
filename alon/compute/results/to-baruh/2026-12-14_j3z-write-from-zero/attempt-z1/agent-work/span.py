"""Maps of one game while x is in a range, side by side.   span.py CALL EPISODE X0 X1 [first_row] [per_line]"""
import sys

import numpy as np

call, e, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
row0 = int(sys.argv[5]) if len(sys.argv) > 5 else 3
per = int(sys.argv[6]) if len(sys.argv) > 6 else 14
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"], t["q"]
CH = np.array(list(".#EM"))
idx = np.flatnonzero((ep == e) & (x >= x0) & (x <= x1))
for a in range(0, len(idx), per):
    part = idx[a:a + per]
    print("    " + " ".join(f"s{step[i]:<5d}x{x[i]:<5d}    "[:16] for i in part))
    print("    " + " ".join((f"a{act[i]}" + ("R" if rnd[i] else " ") + f" dq{q[i][1] - q[i][0]:+7.1f}     ")[:16] for i in part))
    for rr in range(row0, 13):
        print(f"{rr:2d}  " + " ".join("".join(CH[pic[i][rr]]) for i in part))
    print()
