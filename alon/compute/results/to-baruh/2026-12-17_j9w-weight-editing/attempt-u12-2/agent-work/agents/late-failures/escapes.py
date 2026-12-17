"""How did games escape a stuck state at a pipe? print the 12 decisions before x first exceeds X (pipe top crossing).
python escapes.py XBLOCK XCLEAR   e.g. 700 726 for pipe 3, 880 905 for pipe 4"""
import sys

import numpy as np

from common import load, SHORT

d = load()
ep, step, x, q, act, rnd, H = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"], d["H"]
xb, xc = int(sys.argv[1]), int(sys.argv[2])
for e in np.unique(ep):
    m = np.flatnonzero(ep == e)
    blocked = np.flatnonzero((x[m] >= xb) & (x[m] < xc))
    if len(blocked) == 0:
        continue
    past = np.flatnonzero(x[m] >= xc)
    nstuck = len(blocked)
    if len(past):
        k = past[0]
        seg = m[max(0, k - 12):k + 2]
        print(f"ep {e:2d}: {nstuck:4d} decisions in [{xb},{xc}) before/around; ESCAPED at step {step[m[k]]}: " +
              " ".join(f"{SHORT[act[i]]}{'*' if rnd[i] else ''}({x[i]},{q[i].max():.0f})" for i in seg))
    else:
        print(f"ep {e:2d}: {nstuck:4d} decisions in [{xb},{xc}); NOT escaped; last x {x[m[-1]]}")
