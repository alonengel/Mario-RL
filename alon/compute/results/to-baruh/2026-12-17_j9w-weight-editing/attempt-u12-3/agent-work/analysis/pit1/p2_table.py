"""Per-game approach table x 940-1160 (calls 001 and 000): pos, x, dx, action, A state, feet row, phase, Q info.
python work/analysis/pit1/p2_table.py [CALL]"""
import sys

import numpy as np

from pitcommon import HAS_A, NAMES, SHORT, load_call

calls = [int(sys.argv[1])] if len(sys.argv) > 1 else [1, 0]
for call in calls:
    d = load_call(call)
    t, res = d["t"], d["res"]
    for r in res["episodes"]:
        if r["max_x"] < 1000:
            continue
        e = r["episode"]
        rows = np.flatnonzero(d["ep"] == e)
        outcome = "CROSS" if r["max_x"] > 1140 else "DIES"
        print(f"\n=== call {call} ep {e} max_x {r['max_x']} {outcome}")
        print(" pos    x  dx  act    A? pr  feet top ph  Qmax   Q(RAB) Q(RB) Q(RA) Q(L)  (rel. to max)")
        for p, i in enumerate(rows):
            if d["x"][i] < 940 or np.isnan(d["y"][i]):
                continue
            if d["x"][i] > 1160:
                break
            a = d["act"][i]
            q = d["q"][i]
            qm = q.max()
            press = HAS_A[a] and not d["prevA"][i]
            print(f"{p:4d} {d['x'][i]:4d} {d['dx'][i]:3d}  {SHORT[NAMES[a]] + ('*' if d['rnd'][i] else ''):5s}  "
                  f"{'A' if HAS_A[a] else '.'}  {'P' if press else ' '}  {d['y'][i]:4.0f} {d['top'][i]:3.0f} {d['phase'][i]}  "
                  f"{qm:6.1f}  {q[4]-qm:6.2f} {q[3]-qm:6.2f} {q[2]-qm:6.2f} {q[6]-qm:6.2f}")
