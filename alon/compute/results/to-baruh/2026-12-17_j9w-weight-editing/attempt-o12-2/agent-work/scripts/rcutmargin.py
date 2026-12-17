"""Distribution of (raw best - raw R) in bias-R decisions, by context.  python rcutmargin.py CALLDIR BIAS"""
import sys

import numpy as np

HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d, bias = sys.argv[1], float(sys.argv[2])
t = np.load(f"{d}/trace.npz")
ep, act, xb, q, rnd = t["episode"], t["action"], t["x_before"], t["q"], t["random"]
n = len(ep)
same = np.r_[False, ep[1:] == ep[:-1]]
still = same & np.r_[False, xb[1:] == xb[:-1]]
phase = np.full(n, -1)
for s in range(1, n):
    if same[s] and HAS_A[act[s]] and not HAS_A[act[s - 1]]:
        for j in range(s + 1, min(n, s + 9)):
            if ep[j] != ep[s]:
                break
            phase[j] = j - s
            if not HAS_A[act[j]]:
                break
q0 = q.copy(); q0[:, 1] -= bias
gap = q0.max(1) - q0[:, 1]
byb = (act == 1) & ~rnd & (q0.argmax(1) != 1)
for name, m in (("jump cuts", byb & (phase >= 1) & ~still), ("still escapes", byb & still), ("other moving", byb & ~still & (phase < 1))):
    g = gap[m]
    print(f"{name:14s} n={m.sum():3d}  gap quantiles 10/25/50/75/90: " + " ".join(f"{np.percentile(g, p):.2f}" for p in (10, 25, 50, 75, 90))
          + f"   frac gap<0.85: {np.mean(g < 0.85):.0%}")
