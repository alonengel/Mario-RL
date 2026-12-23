"""Statistic: Mario x minus scroll at checkpoints along the level, per game (to see where it grows)."""
import json, sys
import numpy as np
sys.path.insert(0, "work")
from util import load_trace
call = int(sys.argv[1])
t = load_trace(call)
s = np.load(f"work/scroll_{call:03d}.npy")
res = json.load(open(f"log/calls/{call:03d}/result.json"))
ep, x = t["episode"], t["x_before"]
cps = [300, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2150, 2300, 2420, 2600, 2900]
print("ep  max_x | offset at x =", cps)
for e in range(len(res["episodes"])):
    idx = np.flatnonzero(ep == e)
    row = []
    for c in cps:
        j = idx[x[idx] >= c]
        row.append(f"{x[j[0]] - s[j[0]]:5.0f}" if len(j) else "    -")
    print(f"{e:2d} {res['episodes'][e]['max_x']:5d} |", " ".join(row))
