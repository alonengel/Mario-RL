"""Time course of the most active hidden units over part of an episode: a17 CALL EP START COUNT [min_mean]"""
import sys
import numpy as np
from lib import load_call, load_w, episodes, ACT

call, ep, start, count = (int(v) for v in sys.argv[1:5])
tr, res = load_call(call)
w = load_w()
W9 = w["9.weight"].astype(float)
W9c = W9 - W9.mean(0, keepdims=True)
sl = dict(episodes(tr))[ep]
h = tr["hidden"][sl].astype(float)[start:start + count]
x, a, rnd = tr["x_before"][sl][start:start + count], tr["action"][sl][start:start + count], tr["random"][sl][start:start + count]
units = np.flatnonzero(h.max(0) > 6)
# sort by A-preference: mean centered weight of A actions minus no-A right actions
apref = W9c[[2, 4], :].mean(0) - W9c[[1, 3], :].mean(0)
units = units[np.argsort(-apref[units])]
print("      x  act    " + " ".join(f"{u:4d}" for u in units))
print("  A-pref (x100) " + " ".join(f"{int(round(100 * apref[u])):4d}" for u in units))
for i in range(len(x)):
    print(f"{start + i:3d} {int(x[i]):4d} {ACT[a[i]]:6s}{'*' if rnd[i] else ' '}" + " ".join(f"{int(round(v)):4d}" for v in h[i, units]))
