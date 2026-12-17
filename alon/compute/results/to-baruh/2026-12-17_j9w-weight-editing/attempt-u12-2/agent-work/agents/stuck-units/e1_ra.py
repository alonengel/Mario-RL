"""Offline check: boost R+A (row 2) on the stuck-specific units 322, 349, 367, 379 by delta each."""
import sys
import numpy as np
from common import load, NAMES
from evaltool import evaluate, list_changes, data

d = data()
w = d["w"]
delta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
row = int(sys.argv[2]) if len(sys.argv) > 2 else 2
units = [int(u) for u in sys.argv[3].split(",")] if len(sys.argv) > 3 else [322, 349, 367, 379]
wn = {k: v.copy() for k, v in w.items()}
for h in units:
    wn["9.weight"][row, h] += np.float32(delta)
out = evaluate(wn, f"W9[{NAMES[row]}, {units}] += {delta}")
print("  changed intermediate/normal states:")
list_changes(out, (1, 2), maxn=80)
