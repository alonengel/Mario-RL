"""List the recorded decisions of a call where a given rule (of a check module) is on, with what happened next.
   fired.py MODULE CALL RULE"""
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
mod = importlib.import_module(sys.argv[1])
t = np.load(f"log/calls/{sys.argv[2]}/trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
name = sys.argv[3]
last = {int(e): int(step[ep == e].max()) for e in np.unique(ep)}
for i in range(3, len(ep) - 1):
    if ep[i - 3] != ep[i]:
        continue
    d, r = mod.rules(np.stack([pic[i - 3], pic[i - 2], pic[i - 1], pic[i]]))
    if r[name] > 0:
        f = mod.feet(pic[i])
        nxt = mod.feet(pic[i + 1]) if ep[i + 1] == ep[i] else None
        en = sorted(int(c) - f[0][1] for rr, c in zip(*np.nonzero(pic[i] == 2)) if rr == f[0][0]) if f else []
        print(f"ep {ep[i]:2d} s{step[i]:4d} x{x[i]:5d} act a{act[i]}{'R' if rnd[i] else ' '} mario {f} same-row enemies dx {en} "
              f"-> next {nxt} | game ends at s{last[int(ep[i])]}")
