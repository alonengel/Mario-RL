"""Compact view of jumps inside an x range for all episodes: press position, enemy offsets at press, A count, landing."""
import sys
import numpy as np
call, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, rnd, pic = (t[k] for k in ("episode", "step", "x_before", "action", "random", "picture"))
def mario(p):
    ys, xs = np.nonzero(p == 3)
    return (int(ys.max()), int(xs[ys.argmax()])) if len(ys) else None
def en_rel(p, m):
    return sorted((int(b) - m[1], int(a)) for a, b in zip(*np.nonzero(p == 2)))
for e in range(30):
    idx = np.flatnonzero((ep == e) & (x >= x0) & (x <= x1))
    if len(idx) == 0:
        continue
    last = np.flatnonzero(ep == e)[-1]
    died_here = x0 <= x[last] <= x1
    out = []
    prev_row = None
    for i in idx:
        m = mario(pic[i])
        if m is None:
            out.append("gone"); break
        tag = f"{'A' if act[i] else '.'}{'r' if rnd[i] else ''}"
        out.append(f"{x[i]}:{m[0]}{tag}[{' '.join(str(d) for d, r in en_rel(pic[i], m) if -1 <= d <= 8)}]")
    print(f"ep {e:2d} {'DIED' if died_here else 'ok  '} " + " ".join(out))
