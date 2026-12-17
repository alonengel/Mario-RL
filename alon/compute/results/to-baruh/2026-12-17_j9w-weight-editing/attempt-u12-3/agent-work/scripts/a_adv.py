"""A-advantage analysis: for decisions whose chosen action holds A, how much better the network rates it than
the same action without A, as a function of how many consecutive decisions A has been held.
python a_adv.py CALL"""
import sys

import numpy as np

from common import load_trace

PAIR = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}  # A-variant -> same buttons without A
HAS_A = np.array([a in PAIR for a in range(12)])

call = int(sys.argv[1])
t, _ = load_trace(call)
ep, act, q, rnd, x = t["episode"], t["action"], t["q"], t["random"], t["x_before"]
n = len(ep)
hold = np.zeros(n, int)  # number of consecutive decisions (including this one) with A held
for i in range(n):
    if HAS_A[act[i]]:
        hold[i] = 1 + (hold[i - 1] if i > 0 and ep[i - 1] == ep[i] else 0)
# A-advantage of the chosen action vs its no-A twin, policy decisions only
rows = [i for i in range(n) if HAS_A[act[i]] and not rnd[i]]
adv = np.array([q[i, act[i]] - q[i, PAIR[act[i]]] for i in rows])
hv = hold[rows]
qmax = q[rows].max(1)
print("policy decisions holding A:", len(rows))
for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 10), (11, 15), (16, 10 ** 6)]:
    m = (hv >= lo) & (hv <= hi)
    for name, mm in (("Qmax>20", m & (qmax > 20)), ("Qmax<=20", m & (qmax <= 20))):
        if mm.sum() == 0:
            continue
        a = adv[mm]
        print(f"hold {lo:2d}-{hi if hi < 10 ** 6 else 'inf':>3}  {name:8s} n={mm.sum():5d}  A-adv: "
              f"p10 {np.percentile(a, 10):6.2f} p25 {np.percentile(a, 25):6.2f} med {np.median(a):6.2f} "
              f"p75 {np.percentile(a, 75):6.2f} p90 {np.percentile(a, 90):6.2f}  frac<0.5 {np.mean(a < 0.5):.2f} frac<1 {np.mean(a < 1):.2f}")
# Decisions WITHOUT A: how close is the best A-variant (would a bonus to A flip them?)
rows2 = [i for i in range(n) if not HAS_A[act[i]] and not rnd[i]]
gap = np.array([q[i, act[i]] - max(q[i, a] for a in PAIR) for i in rows2])
print("\npolicy decisions without A:", len(rows2), " gap to best A-action: p10 %.2f med %.2f p90 %.2f" % (
    np.percentile(gap, 10), np.median(gap), np.percentile(gap, 90)))
