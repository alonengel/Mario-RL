"""Joint view of z122 (goomba-close unit) and gating candidates (z432, z153) over all exact states of calls 0-2.
For D = relu(z122 - a*zG - T): where is D positive? python gate.py G a T"""
import sys

import numpy as np

from common import CUR, load_net, qh, trace

G, a, T = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
w = load_net(CUR)
TARGET = {(1, 2): (203, 207), (2, 20): (206, 210), (1, 26): (227, 230), (1, 28): (203, 206), (0, 2): (382, 386)}
rows = []
for call in (0, 1, 2):
    t = trace(call)
    q, h, z = qh(w, t["feat"])
    D = np.maximum(z[:, 122] - a * z[:, G] - T, 0)
    for i in np.flatnonzero(t["exact"]):
        tg = any(c == call and t["episode"][i] == e and s0 <= t["step"][i] <= s1 for (c, e), (s0, s1) in TARGET.items())
        rows.append((call, t["episode"][i], t["step"][i], t["x_before"][i], z[i, 122], z[i, G], D[i], tg))
X = np.array([r[3] for r in rows])
Z122 = np.array([r[4] for r in rows])
ZG = np.array([r[5] for r in rows])
D = np.array([r[6] for r in rows])
TG = np.array([r[7] for r in rows])
print(f"D = relu(z122 - {a}*z{G} - {T})")
print("targets:", " ".join(f"{d:.1f}" for d in D[TG]))
for (x0, x1) in [(0, 240), (240, 340), (340, 600), (600, 735), (735, 905), (905, 1400), (1400, 1480), (1480, 1600),
                 (1600, 2000)]:
    m = (X >= x0) & (X < x1) & ~TG
    if m.sum() == 0:
        continue
    print(f"x {x0:4d}-{x1:4d}: n={m.sum():5d} z122 p50 {np.median(Z122[m]):6.1f} p99 {np.percentile(Z122[m], 99):6.1f} | "
          f"z{G} p1 {np.percentile(ZG[m], 1):6.1f} p50 {np.median(ZG[m]):6.1f} | D>0: {(D[m] > 0).sum()} max {D[m].max():.1f}")
for j in np.flatnonzero((D > 0) & ~TG)[:40]:
    r = rows[j]
    print(f"   non-target D>0: c{r[0]} e{r[1]} s{r[2]} x{r[3]} z122 {r[4]:.1f} z{G} {r[5]:.1f} D {r[6]:.1f}")
