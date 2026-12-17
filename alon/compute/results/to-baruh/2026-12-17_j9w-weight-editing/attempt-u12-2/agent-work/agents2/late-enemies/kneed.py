"""For every recorded decision (calls 0-2, exact, non-random) with unit 122 active: the weight k on W9[a,122] needed for
action a to become greedy (current network), k_a = (maxQ - Q[a]) / h122, for a in {A, L+A, R+A, R+A+B, R+B}. Also with
the transfer variant (A gets +k, L+A gets -k). Prints per region the distribution and the individual rows at x>=735."""
import sys

import numpy as np

from common import CUR, SHORT, load_net, qh, trace

w = load_net(CUR)
rows = []
for call in (0, 1, 2):
    t = trace(call)
    q, h, z = qh(w, t["feat"])
    m = (h[:, 122] > 0) & t["exact"]
    for i in np.flatnonzero(m):
        qq = q[i]
        mq = qq.max()
        hh = h[i, 122]
        kA = (mq - qq[5]) / hh
        # transfer: Q[A] + k h vs max over others where L+A loses k h
        others = np.delete(qq, [5])
        # need smallest k with qq[5] + k hh > max(others_k), others_k = others except L+A reduced
        # solve piecewise: candidates are max over non-L+A others, and L+A - k hh
        nonla = np.delete(qq, [5, 7]).max()
        k1 = (nonla - qq[5]) / hh  # beat all non-L+A
        k2 = (qq[7] - qq[5]) / (2 * hh)  # beat L+A (which drops)
        kT = max(k1, k2, 0)
        rows.append((call, t["episode"][i], t["step"][i], t["x_before"][i], SHORT[int(qq.argmax())], SHORT[t["action"][i]],
                     bool(t["random"][i]), hh, kA, kT))
x = np.array([r[3] for r in rows])
kA = np.array([r[8] for r in rows])
kT = np.array([r[9] for r in rows])
rnd = np.array([r[6] for r in rows])
for (x0, x1) in [(240, 330), (735, 810), (810, 1400), (1400, 1600)]:
    m = (x >= x0) & (x < x1) & ~rnd
    print(f"x {x0}-{x1}: n={m.sum()}  k_A: min {kA[m].min():.3f} p10 {np.percentile(kA[m], 10):.3f} p50 {np.median(kA[m]):.3f}"
          f" | transfer k: min {kT[m].min():.3f} p10 {np.percentile(kT[m], 10):.3f} p50 {np.median(kT[m]):.3f}")
    srt = np.argsort(kA[m])[:12]
    for j in np.flatnonzero(m)[srt]:
        r = rows[j]
        print(f"    c{r[0]} e{r[1]:2d} s{r[2]:4d} x{r[3]:5d} greedy {r[4]:>3s} played {r[5]:>3s} h122 {r[7]:5.1f} kA {r[8]:.3f} kT {r[9]:.3f}")
