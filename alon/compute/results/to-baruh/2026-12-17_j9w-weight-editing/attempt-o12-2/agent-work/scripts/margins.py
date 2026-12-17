"""Margins (Q_best - Q_a) per situation class.  python margins.py CALLDIR"""
import sys

import numpy as np

A = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
d = sys.argv[1]
t = np.load(f"{d}/trace.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
n = len(ep)
nxt = np.full(n, -1)
nxt[:-1] = np.where(ep[1:] == ep[:-1], xb[1:], -1)
prv = np.full(n, -1)
prv[1:] = np.where(ep[1:] == ep[:-1], xb[:-1], -1)
still = (prv == xb)
# running max x within episode (before this decision)
runmax = np.zeros(n, int)
for e in np.unique(ep):
    m = np.flatnonzero(ep == e)
    runmax[m] = np.maximum.accumulate(xb[m])
classes = {
    "moving (dx>=6)": (nxt - xb >= 6),
    "still, any": still,
    "still 610-619": still & (xb >= 610) & (xb <= 619),
    "still 810-819": still & (xb >= 810) & (xb <= 819),
    "pipe3 base 714-723 (not yet passed)": (xb >= 714) & (xb <= 723) & (runmax <= 724),
    "pipe4 base 884-899 (not yet passed)": (xb >= 884) & (xb <= 899) & (runmax <= 900),
}
best = q.max(1)
for name, m in classes.items():
    m = m & ~rnd
    if m.sum() == 0:
        continue
    mg = best[m, None] - q[m]
    print(f"\n{name}: {m.sum()} decisions, mean Qbest {best[m].mean():.2f}")
    for a in range(12):
        v = mg[:, a]
        print(f"   {A[a]:6s} chosen {np.mean(v == 0):5.1%}  margin median {np.median(v):6.2f}  p25 {np.percentile(v, 25):6.2f}  p75 {np.percentile(v, 75):6.2f}  frac<0.5 {np.mean(v < 0.5):5.1%}")
