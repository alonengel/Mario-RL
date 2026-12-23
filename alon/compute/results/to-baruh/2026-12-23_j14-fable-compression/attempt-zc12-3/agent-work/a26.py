import sys, numpy as np
sys.path.insert(0, "work")
from util import *
t = load(1); S = np.load("work/S1.npy"); q = t["q"]
np.set_printoptions(linewidth=250, precision=2, suppress=True)
tot = np.maximum(q[:, 3], q[:, 4])
known = S < 622
print("known part: winning vote percentiles 0.5/1/5/25/50:", np.percentile(tot[known], [0.5, 1, 5, 25, 50]))
print("known part: margin |Q4-Q3| percentiles 1/5/25/50:", np.percentile(np.abs(q[known, 4] - q[known, 3]), [1, 5, 25, 50]))
for a in range(600, 1320, 60):
    m = (S >= a) & (S < a + 60)
    if m.sum(): print(f"S {a}-{a+60}: n={m.sum():5d} Q3 median {np.median(q[m,3]):.2f} (10% {np.percentile(q[m,3],10):.2f}, 90% {np.percentile(q[m,3],90):.2f})  Q4 median {np.median(q[m,4]):.2f} 90% {np.percentile(q[m,4],90):.2f}")
