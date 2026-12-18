import numpy as np, sys
call = sys.argv[1]; delta = float(sys.argv[2])
t = np.load(f"log/calls/{call}/trace.npz"); L = np.load(f"work/loc_{call}.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"].astype(float); a = t["action"]; r = t["random"]
same = (ep[1:] == ep[:-1]) & (st[1:] == st[:-1] + 1)
dx1 = np.zeros(len(x)); dx1[1:] = np.where(same, x[1:] - x[:-1], 0)
healthy = (q.max(1) > 30) & (dx1 >= 6)
best = q.argmax(1)
s = np.sort(q, 1); margin = s[:, -1] - s[:, -2]
second = np.argsort(q, 1)[:, -2]
m = healthy & (best == 4)
print("healthy states where 4 is best:", m.sum(), " with margin <", delta, ":", (m & (margin < delta)).sum())
print("second-best action among those weak 4s:", np.bincount(second[m & (margin < delta)], minlength=12))
bins = np.arange(0, 1900, 50)
h1, _ = np.histogram(x[m & (margin < delta)], bins); h2, _ = np.histogram(x[m], bins)
print("x bin: weak4/all4 ->", " ".join(f"{b}:{u}/{v}" for b, u, v in zip(bins[:-1], h1, h2) if v))
# per-episode strings around takeoffs: show for each episode the sequence of (x, margin) where 4 is best and prev best was non-A (takeoff candidates)
A = [2, 4, 5, 7, 9]
tk = m.copy(); tk[1:] &= ~np.isin(best[:-1], A)
print("takeoff-like 4s (previous choice non-A): n", tk.sum(), " weak:", (tk & (margin < delta)).sum())
h1, _ = np.histogram(x[tk & (margin < delta)], bins); h2, _ = np.histogram(x[tk], bins)
print("x bin: weak/all takeoff-like ->", " ".join(f"{b}:{u}/{v}" for b, u, v in zip(bins[:-1], h1, h2) if v))
