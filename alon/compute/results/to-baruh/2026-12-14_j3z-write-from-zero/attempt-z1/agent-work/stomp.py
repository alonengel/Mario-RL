"""Statistics about stomps (to understand the game): after Mario comes down on an enemy, how long and how high is
the bounce, and does holding A during the stomp decision change it?   stomp.py CALL [CALL ...]
A stomp is taken to be: the number of enemy cells drops by one from one look to the next, Mario was in the air above
the ground row in the first look, with an enemy in his column or the next one on the ground row."""
import sys
from collections import Counter

import numpy as np


def feet(p):
    ys, xs = np.nonzero(p == 3)
    if len(ys) == 0:
        return None
    i = ys.argmax()
    return int(ys[i]), int(xs[i])


tab = Counter()
shown = 0
for call in sys.argv[1:]:
    t = np.load(f"log/calls/{call}/trace.npz")
    ep, act, pic, step = t["episode"], t["action"], t["picture"], t["step"]
    for i in range(1, len(ep) - 10):
        if ep[i + 9] != ep[i] or ep[i - 1] != ep[i]:
            continue
        f = feet(pic[i])
        if not f or f[0] not in (8, 9) or pic[i][10].tolist().count(2) - pic[i + 1][10].tolist().count(2) != 1:
            continue
        y, x = f
        if not any(0 <= x + d < 16 and pic[i][10, x + d] == 2 for d in (0, 1)):
            continue
        fp = feet(pic[i - 1])
        if not fp or fp[0] > y:      # he must be coming down
            continue
        rows = []
        for j in range(i + 1, i + 9):
            g = feet(pic[j])
            rows.append(g[0] if g else -1)
        air_len = next((k for k, r in enumerate(rows) if r == 10), 8)
        top = min(r for r in rows[:max(air_len, 1)] if r >= 0) if rows else -1
        key = (int(act[i]), int(act[i + 1]))
        tab[(key, air_len, top)] += 1
        if shown < 12:
            shown += 1
            print(f"call {call} ep {ep[i]} s{step[i]} mario row {y} acts {act[i:i + 6].tolist()} rows after {rows}")
print("A at the stomp look, A at the next look | looks until row 10 | highest row : count")
for k in sorted(tab):
    print(" ", k, tab[k])
