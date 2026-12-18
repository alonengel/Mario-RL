import numpy as np, sys
t = np.load("log/calls/000/trace.npz")
ep = t["episode"]; st = t["step"]; pic = t["picture"]
np.set_printoptions(linewidth=250)
def show(e, s, r0, r1, c0, c1):
    i = np.flatnonzero((ep == e) & (st == s))[0]
    print(f"ep {e} step {s} x {t['x_before'][i]} rows {r0}-{r1} cols {c0}-{c1}")
    print(pic[i, r0:r1, c0:c1])
show(8, 37, 42, 60, 30, 52)
show(8, 40, 56, 76, 30, 60)
# histogram of pixel values overall
i = np.flatnonzero((ep == 8) & (st == 40))[0]
v, c = np.unique(pic[i], return_counts=True)
print(dict(zip(v.tolist(), c.tolist())))
