import numpy as np, sys
t = np.load("log/calls/000/trace.npz"); L = np.load("work/loc_000.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]; r = t["random"]; q = t["q"].astype(float)
A = [2, 4, 5, 7, 9]; NA = [0, 1, 3, 6, 8, 10, 11]
gapA = q[:, A].max(1) - q[:, NA].max(1)          # >0: the net prefers pressing A
js, jrow = L["js"], L["jrow"]
ok = js >= 0.75
same = (ep[1:] == ep[:-1]) & (st[1:] == st[:-1] + 1)
dv = np.full(len(ep), np.nan)
idx = np.flatnonzero(same & ok[1:] & ok[:-1]) + 1
dv[idx] = jrow[idx] - jrow[idx - 1]
maxq = q.max(1)
def rep(name, m):
    g = gapA[m]
    print(f"{name:28s} n={m.sum():5d}  net prefers A: {np.mean(g > 0):.2f}  gap pctiles 10/25/50/75/90: " + " ".join(f"{v:6.2f}" for v in np.percentile(g, [10, 25, 50, 75, 90])))
rep("all", np.ones(len(ep), bool))
rep("rising (dv<=-2)", dv <= -2)
rep("near apex (|dv|<=1)", np.abs(dv) <= 1)
rep("falling (dv>=2)", dv >= 2)
healthy = maxq > 30
rep("healthy rising", (dv <= -2) & healthy)
rep("healthy apex", (np.abs(dv) <= 1) & healthy)
rep("healthy falling", (dv >= 2) & healthy)
rep("hopeless (maxq<10)", maxq < 10)
rep("healthy all", healthy)
# among rising healthy frames where the net prefers A, how big is the margin
m = (dv <= -2) & healthy & (gapA > 0)
print("rising healthy & prefers A: margin pctiles 10/25/50:", np.percentile(gapA[m], [10, 25, 50]))
