"""Last N decisions of selected games: x, action, A-run, Qmax and top-3 Q. python endings.py CALL N EP [EP ...]"""
import sys

import numpy as np

from common import NAMES, load_trace

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
call, n = int(sys.argv[1]), int(sys.argv[2])
t, res = load_trace(call)
for e in map(int, sys.argv[3:]):
    rows = np.flatnonzero(t["episode"] == e)
    r = res["episodes"][e]
    print(f"--- ep {e}: max_x {r['max_x']} {r['end']}")
    run = 0
    runs = []
    for i in rows:
        run = run + 1 if HAS_A[t["action"][i]] else 0
        runs.append(run)
    for k in range(max(0, len(rows) - n), len(rows)):
        i = rows[k]
        q = t["q"][i]
        top = np.argsort(-q)[:3]
        print(f"  pos {k:4d} x {t['x_before'][i]:4d} {NAMES[t['action'][i]]:6s}{'*' if t['random'][i] else ' '} A{runs[k]:<2d} "
              f"Qmax {q.max():7.2f} | " + " ".join(f"{NAMES[j]}={q[j]:.2f}" for j in top))
