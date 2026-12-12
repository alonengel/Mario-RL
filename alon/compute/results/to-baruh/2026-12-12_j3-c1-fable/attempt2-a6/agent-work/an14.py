import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/000/trace.npz"); z = np.load("work/feats_000.npz")
f = z["f"].reshape(-1, 64, 7, 7); valid = z["valid"]
x = t["x_before"]; P = t["picture"]
def pit_left(p):
    sky = (p[75:83, :] == 137).all(axis=0)
    c = np.flatnonzero(sky)
    return int(c[0]) if c.size else -1
cols = list(range(54, 84))
for name, lo, hi in (("pit1", 960, 1104), ("pit2", 1230, 1376)):
    m = np.flatnonzero(valid & (x >= lo) & (x <= hi))
    pc = np.array([pit_left(P[i]) for i in m])
    print(name, "pit col:   " + " ".join(f"{c:4d}" for c in cols))
    print("     n          " + " ".join(f"{(pc==c).sum():4d}" for c in cols))
    for (ch, r, c6) in [(40,6,6),(43,6,6),(37,6,6),(4,6,6),(3,6,6),(6,6,6),(18,6,6),(40,6,5),(43,6,5),(40,5,6),(6,5,6),(18,5,6)]:
        vals = [f[m][pc==c][:, ch, r, c6].mean() if (pc==c).any() else np.nan for c in cols]
        print(f" ch{ch:2d} r{r} c{c6}    " + " ".join(f"{v:4.2f}" for v in vals))
