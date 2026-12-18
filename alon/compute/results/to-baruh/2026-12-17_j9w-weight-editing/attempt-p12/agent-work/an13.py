import numpy as np, sys
t = np.load("log/calls/000/trace.npz")
X = np.load("work/X_000.npy"); valid = np.load("work/valid_000.npy")
ep = t["episode"]; st = t["step"]; pic = t["picture"]
c = pic[:, 9, 29].astype(int)
print("coin pixel value counts:", dict(zip(*np.unique(c, return_counts=True))))
ph = np.where(c > 150, 0, np.where(c > 100, 1, 2))      # 0 bright, 1 mid, 2 dark (newest frame)
# cycle position: number of decisions since the bright phase began, from the run structure
pos = np.full(len(c), -1)
for e in np.unique(ep):
    m = np.flatnonzero(ep == e)
    p = ph[m]
    # find a bright->mid transition, then count
    k0 = None
    for j in range(1, len(m)):
        if p[j - 1] == 0 and p[j] == 1: k0 = j; break
    if k0 is None: continue
    pos[m] = (np.arange(len(m)) - k0 + 6) % 12        # position 6 = first mid after bright
# consistency check of the 12-cycle
exp = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1])
okc = exp[pos] == ph
print("cycle consistency:", okc.mean(), "by episode min:", min(okc[ep == e].mean() for e in np.unique(ep)))
np.save("work/pos_000.npy", pos)
# candidate conv3 features: all 3136; effect of dark-newest (pos 8,9) vs others
v = valid & okc
d = v & np.isin(pos, [8, 9]); o = v & ~np.isin(pos, [8, 9])
md, mo = X[d].mean(0), X[o].mean(0); sd, so = X[d].std(0), X[o].std(0)
dp = (md - mo) / (np.sqrt(0.5 * (sd ** 2 + so ** 2)) + 1e-6)
order = np.argsort(-np.abs(dp))[:25]
print("feature (ch,row,col)  d'   mean dark  mean other  sd dark  sd other   p1/p99 other | p1/p99 dark")
for f in order:
    ch, rc = divmod(int(f), 49); r, cc = divmod(rc, 7)
    print(f"f{f:4d} ({ch:2d},{r},{cc}) {dp[f]:6.2f} {md[f]:8.3f} {mo[f]:8.3f} {sd[f]:7.3f} {so[f]:7.3f}   " + " ".join(f"{q:6.2f}" for q in np.percentile(X[o, f], [1, 99])) + " | " + " ".join(f"{q:6.2f}" for q in np.percentile(X[d, f], [1, 99])))
