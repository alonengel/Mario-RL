"""Pit 1: compare hidden units at the fatal descent re-presses (A pressed while descending, x 1000-1060, feet 52-70)
with the long-jump ascent rows at the same x and feet (A held since a ground take-off 1-4 decisions earlier).
Both calls, recorded hidden. Prints units sorted by |mean difference| / pooled sd, with ranges (overlap check).
Usage: python pit1_contrast.py"""
import numpy as np
from pitlib import load, HOLDS_A

D, A = [], []
for call in (0, 1):
    res, tr, z = load(call)
    xb, rb, act = tr["x_before"], z["mario_row_bottom"], tr["action"]
    ep, st = tr["episode"], tr["step"]
    H = tr["hidden"].astype(np.float32)
    for i in range(2, len(xb) - 1):
        if not (1000 <= xb[i] <= 1060 and 52 <= rb[i] <= 70):
            continue
        if ep[i - 1] != ep[i] or ep[i + 1] != ep[i]:
            continue
        desc = rb[i + 1] > rb[i] + 1 and rb[i] > rb[i - 1]
        asc = rb[i + 1] < rb[i] - 1
        if desc and HOLDS_A[act[i]]:
            D.append((call, ep[i], st[i], H[i]))
        elif asc and HOLDS_A[act[i - 1]]:
            A.append((call, ep[i], st[i], H[i]))
print("descent re-press rows:", [(c, e, s) for c, e, s, _ in D])
print("ascent rows:", len(A))
HD = np.array([d[3] for d in D])
HA = np.array([a[3] for a in A])
sd = np.sqrt((HD.var(0) + HA.var(0)) / 2) + 0.5
dz = (HD.mean(0) - HA.mean(0)) / sd
o = np.argsort(-np.abs(dz))
print("unit  d'    descent mean [min,max]    ascent mean [min,max]")
for u in o[:15]:
    print(f"{u:4d} {dz[u]:+.2f}   {HD[:, u].mean():5.1f} [{HD[:, u].min():5.1f},{HD[:, u].max():5.1f}]   "
          f"{HA[:, u].mean():5.1f} [{HA[:, u].min():5.1f},{HA[:, u].max():5.1f}]")
