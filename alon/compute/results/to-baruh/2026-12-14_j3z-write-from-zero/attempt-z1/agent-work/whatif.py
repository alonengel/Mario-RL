"""What my rules (check2.rules, same as the network) say on the recorded maps of one game.
   whatif.py CALL EPISODE STEP0 STEP1"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib

mod = importlib.import_module(sys.argv[5] if len(sys.argv) > 5 else "check2")
call, e, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
idx = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1)) if s0 >= 0 else np.flatnonzero((ep == e) & (x >= -s0) & (x <= s1))
for i in idx:
    if ep[i - 3] != e:
        continue
    maps = np.stack([pic[i - 3], pic[i - 2], pic[i - 1], pic[i]])
    d, r = mod.rules(maps)
    f = mod.feet(pic[i])
    en = sorted((int(c) - f[0][1], int(rr)) for rr, c in zip(*np.nonzero(pic[i] == 2))) if f else []
    on = {k: int(v) for k, v in r.items() if v}
    print(f"s{step[i]:4d} x{x[i]:5d} recorded a{act[i]}{'R' if rnd[i] else ' '} | new {'JUMP' if d > 0 else '  - '} "
          f"| mario {f} enemies (dx,row) {en} | {on}")
