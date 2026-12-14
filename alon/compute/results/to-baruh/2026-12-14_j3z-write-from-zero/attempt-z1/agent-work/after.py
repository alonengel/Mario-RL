"""For the recorded decisions where two rule sets disagree: what happened in the following decisions
(Mario row, same-row/lower enemies' dx).   after.py OLD NEW CALL [n_after]"""
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
old, new = importlib.import_module(sys.argv[1]), importlib.import_module(sys.argv[2])
t = np.load(f"log/calls/{sys.argv[3]}/trace.npz")
n_after = int(sys.argv[4]) if len(sys.argv) > 4 else 8
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
ends = {int(e): int(step[ep == e].max()) for e in np.unique(ep)}
seen = set()
for i in range(3, len(ep)):
    if ep[i - 3] != ep[i]:
        continue
    m = np.stack([pic[i - 3], pic[i - 2], pic[i - 1], pic[i]])
    if (old.rules(m)[0] > 0) == (new.rules(m)[0] > 0):
        continue
    if (int(ep[i]), int(step[i]) - 1) in seen:  # the continuation of the same event
        seen.add((int(ep[i]), int(step[i])))
        continue
    seen.add((int(ep[i]), int(step[i])))
    line = []
    for j in range(i - 1, min(i + n_after, len(ep))):
        if ep[j] != ep[i]:
            break
        f = new.feet(pic[j])
        if not f:
            line.append("gone")
            continue
        y, mx = f[0]
        en = sorted(int(c) - mx for rr, c in zip(*np.nonzero(pic[j] == 2)) if rr >= y and int(c) - mx >= 0)
        line.append(f"r{y}{'*' if act[j] else ''}{'R' if rnd[j] else ''}:{en}")
    print(f"ep {ep[i]:2d} s{step[i]:4d} x{x[i]:5d} (game ends s{ends[int(ep[i])]}) | " + " ".join(line))
