"""Where does the 'stuck mode' (units 349,322,367,379 active) occur? distribution over x, Q, episodes."""
import numpy as np

from common import load, SHORT

d = load()
ep, x, q, act, rnd, H = d["ep"], d["x"], d["q"], d["act"], d["rnd"], d["H"]
mq = q.max(1)
S = H[:, [349, 322, 367, 379]].sum(1)
print("S quantiles overall:", np.percentile(S, [10, 25, 50, 75, 90]).round(1))
for lo, hi in ((0, 0.01), (0.01, 5), (5, 15), (15, 30), (30, 50), (50, 200)):
    m = (S >= lo) & (S < hi)
    print(f"S in [{lo},{hi}): n={m.sum():5d}  maxQ median {np.median(mq[m]) if m.any() else 0:7.2f}  "
          f"maxQ p10 {np.percentile(mq[m],10) if m.any() else 0:7.2f} p90 {np.percentile(mq[m],90) if m.any() else 0:7.2f}")
print("\nstates with S>=15 by x bin (count, distinct episodes, mean maxQ):")
m = S >= 15
for b in range(0, 2000, 50):
    mm = m & (x >= b) & (x < b + 50)
    if mm.sum():
        print(f"  x {b:4d}-{b+50:4d}: n={mm.sum():5d} eps={len(np.unique(ep[mm])):2d} meanQ={mq[mm].mean():6.2f}")
print("\nstates with 5<=S<15 by x bin:")
m = (S >= 5) & (S < 15)
for b in range(0, 2000, 50):
    mm = m & (x >= b) & (x < b + 50)
    if mm.sum():
        g = mm & ~rnd
        h = np.bincount(act[g], minlength=12)
        print(f"  x {b:4d}-{b+50:4d}: n={mm.sum():5d} eps={len(np.unique(ep[mm])):2d} meanQ={mq[mm].mean():6.2f} greedy: " +
              ", ".join(f"{SHORT[i]}:{h[i]}" for i in np.argsort(-h)[:4] if h[i]))
