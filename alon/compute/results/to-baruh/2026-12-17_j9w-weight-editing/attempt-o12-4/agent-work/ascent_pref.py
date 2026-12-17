"""prefA (best A action minus best non-A action) along held-A sequences that start with a fresh A press."""
import sys
import numpy as np

calls = sys.argv[1].split(",")
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
rows = []
for call in calls:
    t = np.load("log/calls/" + call + "/trace.npz")
    ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
    hasA = np.isin(act, A)
    prefA = q[:, A].max(1) - q[:, N].max(1)
    n = len(ep)
    for i in range(1, n):
        if ep[i] != ep[i - 1] or not hasA[i] or hasA[i - 1]:
            continue
        if q[i].max() < 50:      # only presses made in normal play
            continue
        # follow the held-A run
        k = 0
        while i + k < n and ep[i + k] == ep[i] and hasA[i + k] and k < 9:
            rows.append((k, prefA[i + k], q[i + k].max(), rnd[i + k]))
            k += 1
rows = np.array(rows)
print("held-A runs starting with a fresh press in normal play; prefA by position in the run (greedy only)")
for k in range(9):
    m = (rows[:, 0] == k) & (rows[:, 3] == 0)
    if m.sum() < 5:
        continue
    p = rows[m, 1]
    print("  decision %d of run: n=%4d  prefA pct5/10/25/50: %s   frac<1: %.2f  frac<2: %.2f" % (
        k, m.sum(), np.round(np.percentile(p, [5, 10, 25, 50]), 2), np.mean(p < 1), np.mean(p < 2)))
