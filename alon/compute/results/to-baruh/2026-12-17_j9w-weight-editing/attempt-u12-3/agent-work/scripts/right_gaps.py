"""For policy decisions that are not R+B / R+A+B, in rows where a 'pipe' unit is active: the gap to the best of
{R+B, R+A+B} (the twin with the same A state) and the unit activation. Calls 000 and 001 (recorded hidden; Q of the
network that played). python right_gaps.py UNIT"""
import sys

import numpy as np

from common import NAMES, load_trace

u = int(sys.argv[1])
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
for call in (0, 1):
    t, _ = load_trace(call)
    q, act, rnd, x, h = t["q"], t["action"], t["random"], t["x_before"], t["hidden"].astype(np.float32)
    qmax = q.max(1)
    sel = ~rnd & (h[:, u] > 0.5) & ~np.isin(act, [3, 4]) & (qmax > 5)
    tw = np.where(HAS_A[act], 4, 3)
    gap = q[np.arange(len(q)), act] - q[np.arange(len(q)), tw]
    ratio = gap / np.maximum(h[:, u], 1e-6)  # c needed so that c*h_u > gap
    print(f"=== call {call}, unit {u}: {sel.sum()} non-right policy decisions with Qmax>5 and h_{u}>0.5")
    for lo, hi in ((5, 30), (30, 60), (60, 200)):
        m = sel & (qmax > lo) & (qmax <= hi)
        if m.any():
            hist = np.bincount(act[m], minlength=12)
            print(f"  Qmax ({lo},{hi}] n={m.sum():4d} actions {dict((NAMES[a], int(hist[a])) for a in np.argsort(-hist) if hist[a])}")
            print(f"     h_u median {np.median(h[m, u]):5.1f}; gap to same-A twin p25/p50/p75 {np.percentile(gap[m], 25):5.2f} "
                  f"{np.median(gap[m]):5.2f} {np.percentile(gap[m], 75):5.2f}; c needed p50/p75/p90 "
                  f"{np.median(ratio[m]):5.2f} {np.percentile(ratio[m], 75):5.2f} {np.percentile(ratio[m], 90):5.2f}")
    xs = x[sel]
    print("  x histogram:", np.histogram(xs, bins=[0, 400, 500, 600, 700, 800, 900, 1000, 1200, 1600])[0].tolist())
    # how strongly is the unit on in rows where the policy currently picks R+B or R+A+B in HIGH (collateral scale)
    hi = ~rnd & (qmax > 50)
    print(f"  HIGH rows: unit active in {np.mean(h[hi, u] > 0.5):.3f}, mean when active {h[hi & (h[:, u] > 0.5), u].mean():.2f}")
