"""List, per decision, Mario's feet cell and the enemy cells relative to him for a stretch of the level.
    python work/enemies.py CALL X_FROM X_TO EPISODE
"""
import sys
import numpy as np
ACT = ["--", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
t = np.load(f"log/calls/{int(sys.argv[1]):03d}/trace.npz")
x0, x1, e = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= x0) & (t["x_before"] <= x1))
for i in idx:
    m = t["picture"][i]
    rr, cc = np.nonzero(m == 3)
    if len(rr) == 0:
        print(int(t["step"][i]), int(t["x_before"][i]), "no mario"); continue
    k = int(np.argmax(rr)); r, c = int(rr[k]), int(cc[k])
    er, ec = np.nonzero(m == 2)
    en = " ".join(f"({int(a) - r:+d},{int(b) - c:+d})" for a, b in zip(er, ec))
    g = "G" if r < 12 and m[r + 1, c] == 1 else " "
    wall = "".join("#" if (c + k2 < 16 and m[r, c + k2] == 1) else "." for k2 in range(1, 6))
    print(f"s{int(t['step'][i]):4d} x{int(t['x_before'][i]):5d} feet({r:2d},{c:2d}){g} {ACT[int(t['action'][i])]:4s}{'*' if t['random'][i] else ' '} ahead {wall}  enemies(dr,dc): {en}")
