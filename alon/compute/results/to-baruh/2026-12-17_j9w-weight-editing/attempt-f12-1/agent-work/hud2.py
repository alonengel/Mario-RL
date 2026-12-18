import numpy as np
np.set_printoptions(linewidth=250)
t = np.load("log/calls/000/trace.npz")
ep, st = t["episode"], t["step"]
p = t["picture"]
for E in (3, 9):
    m = np.flatnonzero(ep==E)[:120]
    print("ep",E,"steps",st[m][0],"..")
    print("pix(9,29):", p[m,9,29])
    print("pix(9,30):", p[m,9,30])
v,c = np.unique(p[:,9,29], return_counts=True)
print(dict(zip(v.tolist(),c.tolist())))
# phase vs step number
ph = (p[:,9,29]<120)
for E in range(6):
    m = np.flatnonzero(ep==E)
    dark = st[m][p[m,9,29]<100]
    print("ep",E,"dark steps mod 12:", np.bincount(dark%12, minlength=12), " first steps:", dark[:8])
