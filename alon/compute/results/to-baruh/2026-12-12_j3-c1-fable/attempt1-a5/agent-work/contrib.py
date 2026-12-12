"""Per-decision contributions of the top units in a window: python work/contrib.py CALL EP X0 X1 [k]"""
import sys
import numpy as np

call, e, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
k = int(sys.argv[5]) if len(sys.argv) > 5 else 14
w = dict(np.load("base.npz"))
t = np.load(f"log/calls/{call}/trace.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
idx = np.flatnonzero(ep == e)
a = idx[np.argmax(xb[idx] >= x0)]
b = idx[xb[idx] <= x1][-1]
sel = np.arange(a, b + 1)
H = t["hidden"][sel].astype(np.float32)
d9 = w["9.weight"][1] - w["9.weight"][0]
C = H * d9[None]
dq = q[sel, 1] - q[sel, 0]
top = np.argsort(-np.abs(C).max(0))[:k]
top = top[np.argsort(-np.abs(d9[top]))]
# "background" = everything else
rest = dq - C[:, top].sum(1)
print("x    a   dq   rest |" + "".join(f"{h:6d}" for h in top))
print("                  d9|" + "".join(f"{d9[h]:6.2f}" for h in top))
for n, i in enumerate(sel):
    print(f"{xb[i]:4d} {act[i]}{'R' if rnd[i] else ' '} {dq[n]:5.1f} {rest[n]:5.1f} |" + "".join(f"{C[n, h]:6.2f}" for h in top))
