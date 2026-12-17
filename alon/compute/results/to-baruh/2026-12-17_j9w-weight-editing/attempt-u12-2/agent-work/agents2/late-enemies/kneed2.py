"""Like kneed.py but for every action: smallest k (push per unit of h122 on W9[a,122]) that makes action a greedy, by
region; lists the goomba-1 states with the smallest k (the ones an edit would flip first) for a given action."""
import sys

import numpy as np

from common import CUR, NAMES, SHORT, load_net, qh, trace

act = int(sys.argv[1]) if len(sys.argv) > 1 else 7
w = load_net(CUR)
R = []
for call in (0, 1, 2):
    t = trace(call)
    q, h, z = qh(w, t["feat"])
    m = (h[:, 122] > 0) & t["exact"] & ~t["random"]
    for i in np.flatnonzero(m):
        qq = q[i]
        k = (qq.max() - qq[act]) / h[i, 122]
        R.append((call, t["episode"][i], t["step"][i], t["x_before"][i], SHORT[int(qq.argmax())], h[i, 122], k))
x = np.array([r[3] for r in R])
k = np.array([r[6] for r in R])
print(f"action {NAMES[act]}")
for (x0, x1) in [(240, 330), (735, 810), (810, 1400), (1400, 1600)]:
    m = (x >= x0) & (x < x1)
    nz = m & (k > 0)
    print(f"x {x0}-{x1}: n={m.sum()} already greedy {(m & (k == 0)).sum()} | k to flip: min {k[nz].min():.3f} p10 {np.percentile(k[nz], 10):.3f} p50 {np.median(k[nz]):.3f}")
    for j in np.flatnonzero(nz)[np.argsort(k[nz])][:8]:
        r = R[j]
        print(f"    c{r[0]} e{r[1]:2d} s{r[2]:4d} x{r[3]:5d} greedy {r[4]:>3s} h122 {r[5]:5.1f} k {r[6]:.3f}")
