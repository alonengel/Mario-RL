"""Second pit (level x 1376-1423): approach table x 1250-1460 for the games that reach x >= 1300 (calls 001, 000).
Note: elevated bricks are present in this stretch, so 'G' here only means feet at the ground row 72 (68.5-73)."""
import numpy as np

from pitcommon import HAS_A, NAMES, SHORT, load_call

for call in (1, 0):
    d = load_call(call)
    for r in d["res"]["episodes"]:
        if r["max_x"] < 1300:
            continue
        e = r["episode"]
        rows = np.flatnonzero(d["ep"] == e)
        print(f"\n=== call {call} ep {e} max_x {r['max_x']} {'CROSS' if r['max_x'] > 1430 else 'DIES'}")
        print(" pos    x  dx act   A pr feet ph   Qmax  RAB-max RB-max L-max")
        for p, i in enumerate(rows):
            if d["x"][i] < 1250 or np.isnan(d["y"][i]):
                continue
            a = d["act"][i]
            q = d["q"][i]
            qm = q.max()
            press = HAS_A[a] and not d["prevA"][i]
            print(f"{p:4d} {d['x'][i]:4d} {d['dx'][i]:3d} {SHORT[NAMES[a]] + ('*' if d['rnd'][i] else ''):5s} "
                  f"{'A' if HAS_A[a] else '.'} {'P' if press else ' '}  {d['y'][i]:4.0f} {d['phase'][i]}  {qm:6.1f}  "
                  f"{q[4]-qm:6.2f} {q[3]-qm:6.2f} {q[6]-qm:6.2f}")
