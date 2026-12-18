import sys
import numpy as np
from analyze import load, mario_pos, show, feats
t, r = load(sys.argv[1])
ep, act, x, pic = t["episode"], t["action"], t["x_before"], t["picture"]
pos = [mario_pos(p) for p in pic]
n = len(ep); shown = 0
for i in range(1, n - 1):
    if not (pos[i] and pos[i][0] == 10 and act[i] == 1 and ep[i + 1] == ep[i] and pos[i + 1] and pos[i + 1][0] == 9):
        continue
    j = i + 1; rows = []
    while j < n and ep[j] == ep[i] and pos[j] and pos[j][0] < 10:
        rows.append(pos[j][0]); j += 1
    s = "".join(str(q) for q in rows)
    if s == sys.argv[2]:
        print("episode", ep[i], "take-off step", t["step"][i], "x", x[i], "dx per decision", [int(x[k + 1] - x[k]) for k in range(i, j)],
              "actions", "".join(str(a) + ("*" if rr else "") for a, rr in zip(act[i:j], t["random"][i:j])))
        shown += 1
        if shown <= int(sys.argv[3]):
            show(t, range(i, min(j + 1, n)), top=3)
