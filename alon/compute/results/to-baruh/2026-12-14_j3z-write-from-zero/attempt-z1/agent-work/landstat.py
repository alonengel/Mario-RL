"""Statistics about landings (to understand the game, no weights involved): when A is pressed on the first look
with solid under Mario after a fall, does the jump start?   landstat.py CALL [CALL ...]
For every recorded decision where (no solid under him a decision ago, solid under him now) and the action was 1:
outcome = 'jump' if he is a row higher on the next look, 'none' otherwise; grouped by the rows of the 4 frames."""
import sys
from collections import Counter

import numpy as np


def feet(p):
    ys, xs = np.nonzero(p == 3)
    if len(ys) == 0:
        return None
    i = ys.argmax()
    return int(ys[i]), int(xs[i])


def air(p, f):
    y, x = f
    return not (y + 1 < 13 and p[y + 1, x] == 1)


tab = Counter()
ROW = None
args = sys.argv[1:]
if args[0].startswith("row"):
    ROW = int(args[0][3:])
    args = args[1:]
for call in args:
    t = np.load(f"log/calls/{call}/trace.npz")
    ep, act, pic = t["episode"], t["action"], t["picture"]
    for i in range(3, len(ep) - 1):
        if ep[i - 3] != ep[i] or ep[i + 1] != ep[i]:
            continue
        f = [feet(pic[i - k]) for k in (3, 2, 1, 0)] + [feet(pic[i + 1])]
        if any(v is None for v in f):
            continue
        if air(pic[i - 1], f[2]) and not air(pic[i], f[3]) and (ROW is None or f[3][0] == ROW):
            rows = tuple(v[0] - f[3][0] for v in f[:3])  # rows of frames 0, 1, 2 relative to now (negative = higher)
            if act[i] == 1:
                out = "jump" if f[4][0] < f[3][0] else "none"
            else:
                out = "(a0)"
            tab[(rows, out)] += 1
keys = sorted({k[0] for k in tab})
print("rows of frames 0,1,2 relative to the landing row | pressed: jump started / did not | not pressed")
for k in keys:
    print(f"  {str(k):16s} | {tab[(k, 'jump')]:4d} / {tab[(k, 'none')]:4d} | {tab[(k, '(a0)')]:4d}")
