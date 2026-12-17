"""For each episode: decisions spent in flat states (max Q < 10) and the steps where x first crossed thresholds.
python crossings.py CALL [threshold ...]"""
import json
import sys

import numpy as np

NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
call = int(sys.argv[1])
ths = [int(a) for a in sys.argv[2:]] or [320, 610, 740, 915, 1140, 1430]
t = np.load(f"<packet>/log/calls/{call:03d}/trace.npz")
res = json.load(open(f"<packet>/log/calls/{call:03d}/result.json"))
ep, st, xb, q, act, rnd = (t[k] for k in ["episode", "step", "x_before", "q", "action", "random"])
qmax = q.max(1)
print("ep  end         max_x  len  flat  first step with x >= " + " ".join(f"{h:5d}" for h in ths))
for r in res["episodes"]:
    e = r["episode"]
    m = ep == e
    flat = int((qmax[m] < 10).sum())
    cells = []
    for h in ths:
        j = np.flatnonzero(m & (xb >= h))
        cells.append(f"{st[j[0]]:5d}" if j.size else "    -")
    print(f"{e:2d}  {r['end']:10s}  {r['max_x']:5d} {r['length']:4d} {flat:5d}  " + " ".join(cells))
flat = qmax < 10
print(f"\nflat decisions: {flat.sum()} of {len(flat)}; policy actions there:",
      {NAMES[a]: int(c) for a, c in enumerate(np.bincount(act[flat & ~rnd], minlength=12)) if c})
