"""Where (x, in 50-px buckets) do given rules of a check module fire on a recorded call?
   where.py MODULE CALL RULE [RULE ...]"""
import importlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
mod = importlib.import_module(sys.argv[1])
t = np.load(f"log/calls/{sys.argv[2]}/trace.npz")
ep, x, pic = t["episode"], t["x_before"], t["picture"]
names = sys.argv[3:]
where = {k: Counter() for k in names}
for i in range(3, len(ep)):
    if ep[i - 3] != ep[i]:
        continue
    d, r = mod.rules(np.stack([pic[i - 3], pic[i - 2], pic[i - 1], pic[i]]))
    for k in names:
        if r[k] > 0:
            where[k][int(x[i]) // 50 * 50] += 1
for k, v in where.items():
    print(k, sorted(v.items()))
