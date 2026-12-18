import numpy as np, sys
t = np.load("log/calls/000/trace.npz"); L = np.load("work/loc_000.npz")
X = np.load("work/X_000.npy"); valid = np.load("work/valid_000.npy")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"].astype(float)
js, jrow, ws, wrow = L["js"], L["jrow"], L["ws"], L["wrow"]
ok = js >= 0.75
same = (ep[1:] == ep[:-1]) & (st[1:] == st[:-1] + 1)
dv = np.full(len(ep), np.nan)
idx = np.flatnonzero(same & ok[1:] & ok[:-1]) + 1
dv[idx] = jrow[idx] - jrow[idx - 1]
dx3 = np.zeros(len(x))
for e in np.unique(ep):
    m = np.flatnonzero(ep == e); dx3[m[3:]] = x[m[3:]] - x[m[:-3]]
moving = valid & (dx3 >= 20)
fall = moving & (dv >= 2); rise = moving & (dv <= -2)
ground = moving & (ws >= 0.8) & (ws > js + 0.1)
print("moving:", moving.sum(), "fall", fall.sum(), "rise", rise.sum(), "ground", ground.sum())
def dprime(p, n):
    return (X[p].mean(0) - X[n].mean(0)) / (np.sqrt(0.5 * (X[p].var(0) + X[n].var(0))) + 1e-6)
def auc1(f, p, n):
    a, b = X[p, f], X[n, f]
    return (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
for name, p, n in (("fall vs rise", fall, rise), ("fall vs rise+ground", fall, rise | ground), ("air vs ground", fall | rise, ground)):
    d = dprime(p, n); o = np.argsort(-np.abs(d))[:10]
    print(name)
    for f in o:
        ch, rc = divmod(int(f), 49); r, c = divmod(rc, 7)
        print(f"   f{f:4d} ({ch:2d},{r},{c}) d' {d[f]:6.2f} auc {auc1(f, p, n):.3f}  mean pos {X[p, f].mean():6.2f} neg {X[n, f].mean():6.2f}")
