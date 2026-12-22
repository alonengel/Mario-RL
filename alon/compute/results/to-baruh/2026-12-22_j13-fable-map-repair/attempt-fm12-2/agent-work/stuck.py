"""Where do the time-limit games sit, and what is on in the hidden layer there? python work/stuck.py CALL"""
import sys

import numpy as np

from feat import labels
from lib import ACT, load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = sys.argv[1]
res, t = load(call)
w = dict(np.load(f"log/calls/{int(call):03d}/weights.npz"))
W8 = w["8.weight"]
L = labels(t)
h, q, x = t["hidden"], t["q"], t["x_before"]
non = (h > 0.05).sum(1)
for r in res["episodes"]:
    if r["end"] != "time_limit":
        continue
    m = np.flatnonzero(t["episode"] == r["episode"])
    late = m[len(m) // 4:]
    # the most frequent (x, row, col) states
    keys = [(int(x[j]), int(L["row"][j]), int(L["col"][j])) for j in late]
    from collections import Counter
    c = Counter(keys).most_common(4)
    print(f"ep {r['episode']}: max_x {r['max_x']}  most frequent states (x, row, col): {c}")
    silent = late[non[late] <= 4]
    print(f"   silent decisions: {len(silent)} of {len(late)};  actions in silent states: {np.bincount(t['action'][silent], minlength=12)}")
    for (xx, rr, cc), n in c[:2]:
        js = [j for j in late if x[j] == xx and L["row"][j] == rr and L["col"][j] == cc]
        j = js[len(js) // 2]
        on = np.flatnonzero(h[j] > 0.05)
        print(f"   state x={xx} row={rr} col={cc} (n={n}): units on {[(int(u), round(float(h[j, u]), 2)) for u in on]}")
        order = np.argsort(-q[j])
        print("      q: " + " ".join(f"{ACT[o]}={q[j][o]:.2f}" for o in order))
        print("      best - q[R+A+B] = %.2f, best - q[R+A] = %.2f" % (q[j].max() - q[j][4], q[j].max() - q[j][2]))
