"""From a trace in which A was pressed at landing observations: for each kind of landing, did the jump start?
Kind = how many rows above the landing row Mario was in the 3 frames before (frame 0, 1, 2), e.g. 321 = one row
per decision; and whether he had a solid cell right above him in one of them (a bumped jump)."""
import sys
from collections import defaultdict
import numpy as np
from analyze import load, mario_pos
tab = defaultdict(lambda: [0, 0])
examples = defaultdict(list)
for call in sys.argv[1:]:
    t, r = load(call)
    ep, act, rnd, pic, x, step = t["episode"], t["action"], t["random"], t["picture"], t["x_before"], t["step"]
    pos = [mario_pos(p) for p in pic]
    n = len(ep)
    for i in range(3, n - 1):
        if not (ep[i - 3] == ep[i] == ep[i + 1]):
            continue
        p = pos[i - 3:i + 2]
        if any(q is None for q in p):
            continue
        rows = [q[0] for q in p]
        r3 = rows[3]
        if r3 >= 12 or pic[i][r3 + 1, p[3][1]] != 1:
            continue
        drop = r3 - rows[2]
        if drop < 1 or act[i] != 1 or act[i - 1] == 1:
            continue
        rel = tuple(min(r3 - v, 9) for v in rows[:3])
        bump = any(pos[k][0] > 0 and pic[k][pos[k][0] - 1, pos[k][1]] == 1 for k in range(i - 3, i))
        ground = "ground" if r3 == 10 else "block"
        key = ("".join(str(max(v, 0)) for v in rel), "bumped" if bump else "free", ground)
        jumped = rows[4] == r3 - 1
        tab[key][0 if jumped else 1] += 1
        if len(examples[key]) < 3:
            examples[key].append((int(ep[i]), int(step[i]), int(x[i]), jumped))
print("rows above the landing row in frames 0,1,2 | bumped? | surface | pressed | jump started | share")
for key in sorted(tab):
    a, b = tab[key]
    print(f"{key[0]} {key[1]:6s} {key[2]:6s} {a + b:4d} {a:4d} {a / (a + b):5.2f}   e.g. {examples[key]}")
