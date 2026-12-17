"""Needed push for a 'jump now' vote carried by a thresholded copy relu(pre_U - T):
for the take-off-window rows (PAIR zone, ground, A released, dc1 in [DLO, DHI]) and the late rows (dc1 in [15, DLO)):
pre_U, Q[greedy]-Q[ACTION] (step 2), and the needed weight (gap / (pre_U - T)).
Also: pre_U at the step-2 G1 pivots (unit 10 = relu(pre139-12) active), and the number of rows elsewhere with pre_U > T
by zone, ground/air and A held in the previous decision.
Usage: python work/analysis/pairs/a15_need.py U T ACTION [DLO DHI]"""
import sys
import numpy as np
from pairrows import pair_rows
from pairlib import short

u, T, A = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
DLO = float(sys.argv[4]) if len(sys.argv) > 4 else 28
DHI = float(sys.argv[5]) if len(sys.argv) > 5 else 52
dcz = dict(np.load(__import__("pairlib").HERE / "dc_all.npz", allow_pickle=True))
P = [pair_rows(c, with_goombas=False) for c in range(4)]
cat = lambda k: np.concatenate([p[k] for p in P])  # noqa: E731
pre, x, gnd, aheld, q, h = cat("pre"), cat("x"), cat("gnd"), cat("aheld"), cat("q"), cat("h")
ep, st, rnd = cat("ep"), cat("step"), cat("random")
call = np.concatenate([np.full(len(p["x"]), c) for c, p in enumerate(P)])
dc1 = dcz["dc1"]
pz = (x >= 1424) & (x < 1545)
g = q.argmax(1)
gap = q[np.arange(len(q)), g] - q[:, A]
v = pre[:, u] - T
for name, m in (("TAKE-OFF WINDOW", pz & gnd & (aheld == 0) & (dc1 >= DLO) & (dc1 <= DHI)),
                ("LATE (dc1 15-DLO)", pz & gnd & (aheld == 0) & (dc1 >= 15) & (dc1 < DLO)),
                ("PAIR AIR (dc1 < 60)", pz & ~gnd & (dc1 < 60))):
    print(f"--- {name}: {m.sum()} rows")
    for k in np.flatnonzero(m):
        need = gap[k] / v[k] if v[k] > 0 else np.inf
        print(f"   c{call[k]} ep {ep[k]:2d} s{st[k]:4d} x {x[k]:5d} dc1 {dc1[k]:5.0f} {'*' if rnd[k] else ' '} greedy {short(g[k]):3s} "
              f"gap {gap[k]:6.2f} pre{u} {pre[k, u]:6.2f} need w {need:6.2f}")
print("--- step-2 G1 pivot rows (unit 10 active):")
for k in np.flatnonzero(h[:, 10] > 0):
    print(f"   c{call[k]} ep {ep[k]:2d} s{st[k]:4d} x {x[k]:5d} h10 {h[k, 10]:.2f} greedy {short(g[k])} pre{u} {pre[k, u]:6.2f}")
print(f"--- rows with pre{u} > {T} outside x 1424-1545 (zone x-bins, ground/air, A held prev):")
o = ~pz & (v > 0)
bins = [0, 200, 330, 430, 740, 900, 1140, 1290, 1424, 1545, 9999]
for a, b in zip(bins[:-1], bins[1:]):
    m = o & (x >= a) & (x < b)
    if m.any():
        print(f"   x {a:4d}-{b:4d}: {m.sum():4d} rows; ground {(m & gnd).sum()} (A held {(m & gnd & (aheld == 1)).sum()}), "
              f"air {(m & ~gnd).sum()}; mean excess {v[m].mean():.2f}, max {v[m].max():.2f}")
