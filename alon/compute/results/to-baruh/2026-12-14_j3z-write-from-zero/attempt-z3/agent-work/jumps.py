"""Statistics of jumps in a trace (to understand the game, no fitting): for every take-off from ground level
(Mario row 10 -> row 9 at the next decision) list how many decisions A was held, the row sequence, the number of
decisions until he is back on row 10 and the distance."""
import sys
from collections import defaultdict
import numpy as np
from analyze import load, mario_pos
t, r = load(sys.argv[1])
ep, act, x, pic = t["episode"], t["action"], t["x_before"], t["picture"]
pos = [mario_pos(p) for p in pic]
n = len(ep)
# walking speed
dx = [x[i + 1] - x[i] for i in range(n - 1) if ep[i] == ep[i + 1] and pos[i] and pos[i + 1] and pos[i][0] == 10 == pos[i + 1][0] and act[i] == 0]
print("dx per decision while walking on row 10:", np.unique(dx, return_counts=True))
print("mario columns:", np.unique([p[1] for p in pos if p], return_counts=True))
table = defaultdict(list)
for i in range(1, n - 1):
    if not (pos[i] and pos[i][0] == 10 and act[i] == 1 and ep[i + 1] == ep[i] and pos[i + 1] and pos[i + 1][0] == 9):
        continue
    if pic[i][11, pos[i][1]] != 1:
        continue
    if act[i - 1] == 1 and ep[i - 1] == ep[i]:
        pass
    rows, j, hold, counting = [], i + 1, 1, True
    while j < n and ep[j] == ep[i] and pos[j] and not (pos[j][0] >= 10):
        rows.append(pos[j][0])
        if counting and act[j] == 1:
            hold += 1
        else:
            counting = False
        j += 1
    if j >= n or ep[j] != ep[i] or not pos[j]:
        continue
    # skip jumps that touched something: a solid cell right above Mario at some time, or landing not on row 10 ground
    bump = any(pos[k][0] > 0 and pic[k][pos[k][0] - 1, pos[k][1]] == 1 for k in range(i + 1, j))
    en0 = int((pic[i] == 2).sum()); en1 = int((pic[j] == 2).sum())
    table[(hold, bump)].append((j - i, int(x[j] - x[i]), "".join(str(q) if q < 10 else "X" for q in rows), en0 - en1))
for k in sorted(table):
    v = table[k]
    print(f"hold {k[0]:2d} bump {k[1]!s:5s} n {len(v):3d} decisions {sorted(set(a[0] for a in v))} dx {sorted(set(a[1] for a in v))}")
    for a in v[:6]:
        print("      ", a)
