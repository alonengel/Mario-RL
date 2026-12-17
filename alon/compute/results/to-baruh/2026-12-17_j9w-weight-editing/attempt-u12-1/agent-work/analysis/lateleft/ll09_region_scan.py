"""Coverage scan with explicit regions. Target rows: step-2 greedy-left, non-random, in [TLO, THI), Mario not falling
into a pit (feet row < 76). For every live unit: max pre-activation over all rows of calls 0-3 with x < X1 (must stay
silent), max over [X1, 898) (gap 3-4, reported separately), and how many target rows exceed the x < X1 maximum
(+ margin M). Also the max at the Goomba pair (1440-1560) and the block group (1140-1290).
Usage: python work/analysis/lateleft/ll09_region_scan.py TLO THI [X1=898] [M=0.5]"""
import sys
import numpy as np
from lllib import load, LEFT

TLO, THI = float(sys.argv[1]), float(sys.argv[2])
X1 = float(sys.argv[3]) if len(sys.argv) > 3 else 898
M = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
X, P, T, F = [], [], [], []
for call in (0, 1, 2, 3):
    d = load(call)
    rows = d["rows"]
    x = d["tr"]["x_before"][rows]
    g = d["q2"].argmax(1)
    feet = d["z"]["mario_row_bottom"][rows]
    t = np.isin(g, LEFT) & ~d["tr"]["random"][rows] & (x >= TLO) & (x < THI) & (feet < 76) & (feet >= 0)
    X.append(x)
    P.append(d["pre"])
    T.append(t)
X, P, T = np.concatenate(X), np.concatenate(P), np.concatenate(T)
live = np.flatnonzero((P > 0).mean(0) > 0.001)
m_early = P[X < X1].max(0)
m_g34 = P[(X >= X1) & (X < 898)].max(0) if X1 < 898 else np.full(P.shape[1], np.nan)
m_gp = P[(X >= 1440) & (X < 1560)].max(0)
m_bl = P[(X >= 1140) & (X < 1290)].max(0)
print(f"target rows (greedy-left, x {TLO}-{THI}, not falling): {int(T.sum())}; silent region x < {X1}; margin {M}")
cov = (P[T][:, live] > (m_early[live] + M)[None, :]).sum(0)
order = np.argsort(-cov)
print(f"{'unit':>4s} {'max<X1':>7s} {'max g34':>7s} {'cover':>5s} {'tgt p50':>7s} {'tgt max':>7s} {'gpair':>6s} {'block':>6s}")
for j in order[:20]:
    u = live[j]
    print(f"{u:4d} {m_early[u]:7.1f} {m_g34[u]:7.1f} {cov[j]:5d} {np.median(P[T, u]):7.1f} {P[T, u].max():7.1f} "
          f"{m_gp[u]:6.1f} {m_bl[u]:6.1f}")
