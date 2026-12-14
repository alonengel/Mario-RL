"""Recorded decisions of a call where two rule sets disagree (to see what a change would alter).
   diffrules.py OLD_MODULE NEW_MODULE CALL [X0 X1]"""
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
old, new = importlib.import_module(sys.argv[1]), importlib.import_module(sys.argv[2])
t = np.load(f"log/calls/{sys.argv[3]}/trace.npz")
x0, x1 = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 10 ** 6)
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
n = 0
for i in range(3, len(ep)):
    if ep[i - 3] != ep[i] or not x0 <= x[i] <= x1:
        continue
    m = np.stack([pic[i - 3], pic[i - 2], pic[i - 1], pic[i]])
    d0, r0 = old.rules(m)
    d1, r1 = new.rules(m)
    if (d0 > 0) != (d1 > 0):
        n += 1
        f = new.feet(pic[i])
        on = {k: int(v) for k, v in r1.items() if v}
        print(f"ep {ep[i]:2d} s{step[i]:4d} x{x[i]:5d} act a{act[i]}{'R' if rnd[i] else ' '} mario {f} | old {'JUMP' if d0 > 0 else '-'} "
              f"new {'JUMP' if d1 > 0 else '-'} | {on}")
print("disagreements:", n)
