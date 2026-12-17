"""Full Q vectors (relative to the max) for selected decisions of call 0/1, plus Q[RAB]-Q[RB] and Q[RB]-max.
python work/analysis/pipe3-zone-v2/s5_qrows.py CALL EP FROM TO"""
import sys

import numpy as np

from p3c import HERE, SHORT, load_trace

call, ep, a0, a1 = map(int, sys.argv[1:5])
t, _ = load_trace(call)
P = np.load(HERE / f"lab_{call:03d}.npz")
r = np.flatnonzero(t["episode"] == ep)
print("pos    x  act  ph f  " + " ".join(f"{n:>6s}" for n in SHORT) + " | RAB-RB  max")
for p in range(a0, min(a1, len(r))):
    i = r[p]
    q = t["q"][i]
    qc = q - q.max()
    print(f"{p:3d} {t['x_before'][i]:4d} {SHORT[t['action'][i]]:>4s}{'*' if t['random'][i] else ' '} {'GUDA?'[P['phase'][i]]} {P['f'][i]:2d} "
          + " ".join(f"{v:6.2f}" for v in qc) + f" | {q[4] - q[3]:6.2f} {q.max():6.2f}")
