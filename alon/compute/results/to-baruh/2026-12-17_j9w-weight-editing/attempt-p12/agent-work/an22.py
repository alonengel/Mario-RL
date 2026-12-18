import numpy as np, sys, json
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz"); L = np.load(f"work/loc_{call}.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"].astype(float); a = t["action"]; r = t["random"]
A = [2, 4, 5, 7, 9]; NA = [0, 1, 3, 6, 8, 10, 11]
gap = q[:, A].max(1) - q[:, NA].max(1)
js, jrow = L["js"], L["jrow"]
ok = js >= 0.75
same = (ep[1:] == ep[:-1]) & (st[1:] == st[:-1] + 1)
dv = np.full(len(ep), np.nan); idx = np.flatnonzero(same & ok[1:] & ok[:-1]) + 1; dv[idx] = jrow[idx] - jrow[idx - 1]
dx1 = np.zeros(len(x)); dx1[1:] = np.where(same, x[1:] - x[:-1], 0)
maxq = q.max(1)
healthy = (maxq > 30) & (dx1 >= 6)
state = np.where(dv <= -2, "rise", np.where(dv >= 2, "fall", np.where(np.abs(dv) <= 1, "apex", "unk")))
print("healthy moving states:", healthy.sum(), " A preferred:", (healthy & (gap > 0)).sum())
for d in (0.5, 1.0, 1.5, 2.0, 3.0):
    m = healthy & (gap > 0) & (gap < d)
    c = {s: int((m & (state == s)).sum()) for s in ("rise", "apex", "fall", "unk")}
    tot = {s: int((healthy & (gap > 0) & (state == s)).sum()) for s in ("rise", "apex", "fall", "unk")}
    print(f"delta {d}: flips A->nonA in {m.sum()} states: " + ", ".join(f"{s} {c[s]}/{tot[s]}" for s in c))
# x-histogram of weak A presses (gap<1) vs all A presses in healthy states
bins = np.arange(0, 1900, 100)
h1, _ = np.histogram(x[healthy & (gap > 0) & (gap < 1.0)], bins); h2, _ = np.histogram(x[healthy & (gap > 0)], bins)
print("x bin: weak(<1)/all A-preferred")
print(" ".join(f"{b}:{u}/{v}" for b, u, v in zip(bins[:-1], h1, h2)))
