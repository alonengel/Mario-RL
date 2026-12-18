import sys
import numpy as np
from analyze import load, mario_pos, show
t, r = load(sys.argv[1])
want = int(sys.argv[2]); nshow = int(sys.argv[3]) if len(sys.argv) > 3 else 1
ep, act, x, pic = t["episode"], t["action"], t["x_before"], t["picture"]
pos = [mario_pos(p) for p in pic]
n = len(ep); shown = 0
for i in range(1, n - 1):
    if not (pos[i] and pos[i][0] == 10 and act[i] == 1 and ep[i + 1] == ep[i] and pos[i + 1] and pos[i + 1][0] == 9):
        continue
    j, hold, counting = i + 1, 1, True
    while j < n and ep[j] == ep[i] and pos[j] and pos[j][0] < 10:
        if counting and act[j] == 1: hold += 1
        else: counting = False
        j += 1
    if hold == want and j - i <= 16:
        print("episode", ep[i], "take-off step", t["step"][i], "x", x[i], "decisions", j - i)
        show(t, range(i, min(j + 1, n)), top=2)
        shown += 1
        if shown >= nshow: break
