"""Statistics (to understand the game): at the first observation where Mario is back on row 10 after being
higher (the "landing observation"), was he already standing? Evidence: when action 1 was applied there (random
action, the networks so far never press there) did a jump start (row 9 at the next observation)?
Grouped by the rows of the 3 frames before (the kind of jump)."""
import sys
from collections import defaultdict
import numpy as np
from analyze import load, mario_pos
res = defaultdict(lambda: [0, 0, []])
for call in sys.argv[1:]:
    t, r = load(call)
    ep, act, rnd, pic, x, step = t["episode"], t["action"], t["random"], t["picture"], t["x_before"], t["step"]
    pos = [mario_pos(p) for p in pic]
    n = len(ep)
    for i in range(3, n - 2):
        if not (ep[i - 3] == ep[i] == ep[i + 2]):
            continue
        p = pos[i - 3:i + 3]
        if any(q is None for q in p):
            continue
        rows = [q[0] for q in p]
        if rows[3] != 10 or rows[2] >= 10 or pic[i][11, p[3][1]] != 1:
            continue
        if act[i] != 1:
            continue
        key = "".join(format(v, "x") for v in rows[:3])
        jumped = rows[4] == 9
        # make sure a jump at i+1 is not the explanation: if act[i+1]==1 a jump would show at rows[5]
        res[key][0 if jumped else 1] += 1
        res[key][2].append((int(call), int(ep[i]), int(step[i]), int(x[i]), bool(rnd[i]), rows[4], rows[5]))
for k in sorted(res):
    a, b, lst = res[k]
    print(f"rows before {k}: pressed at the landing observation {a + b} times, jump started {a}, not {b}")
    for it in lst[:8]:
        print("     call %d ep %d s%d x%d random %s next rows %s %s" % it)
