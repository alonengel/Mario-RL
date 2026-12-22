import numpy as np
from common import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
t, r = load_trace(0)
q = t["q"]; a = t["action"]; rnd = t["random"]
print("mean q per action", q.mean(0))
print("std  q per action", q.std(0))
srt = np.sort(q, axis=1)
margin = srt[:, -1] - srt[:, -2]
print("margin pct", np.percentile(margin, [5, 25, 50, 75, 95]))
print("max q pct", np.percentile(srt[:, -1], [5, 25, 50, 75, 95]))
print("max-min pct", np.percentile(srt[:, -1] - srt[:, 0], [5, 25, 50, 75, 95]))
# q centred per-state: mean advantage per action
adv = q - q.max(1, keepdims=True)
print("mean (q - max) per action", adv.mean(0))
# best right-moving action (1,2,3,4) vs best left (6,7,8,9) vs other (0,5,10,11)
R = q[:, [1, 2, 3, 4]].max(1); L = q[:, [6, 7, 8, 9]].max(1); O = q[:, [0, 5, 10, 11]].max(1)
print("frac greedy is right:", np.mean((R >= L) & (R >= O)), "left:", np.mean((L > R) & (L >= O)), "other:", np.mean((O > R) & (O > L)))
print("R - max(L,O) pct", np.percentile(R - np.maximum(L, O), [5, 25, 50, 75, 95]))
# x progress per decision by action (non random)
ep = t["episode"]; x = t["x_before"]
dx = np.zeros(len(x));
same = ep[1:] == ep[:-1]
dx[:-1][same] = (x[1:] - x[:-1])[same]
for k in range(12):
    m = (a == k)
    print(f"{ACT[k]:6s} n={m.sum():5d} mean dx {dx[m].mean():6.2f}")
# time spent per x-zone (decisions per 100 px), aggregated over episodes
bins = np.arange(0, 3300, 100)
hist, _ = np.histogram(x, bins)
print("decisions per 100px zone:")
for b, hh in zip(bins, hist):
    print(f"  {b:4d}: {hh}")
