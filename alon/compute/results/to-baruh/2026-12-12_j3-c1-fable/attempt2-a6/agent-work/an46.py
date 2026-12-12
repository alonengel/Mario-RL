import numpy as np, sys
sys.path.insert(0, "work")
from pipe_det import pipe_left
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; P = t["picture"]
pc = np.full(len(x), -1)
for i in np.flatnonzero((x >= 480) & (x <= 905)): pc[i] = pipe_left(P[i], 44)
np.save("work/pipecol_002.npy", pc)
cols = list(range(44, 80, 2))
feats = [(22, 5, 5), (22, 5, 4), (60, 5, 5), (60, 5, 4), (9, 5, 4), (9, 5, 5), (7, 5, 3), (7, 5, 4), (7, 5, 5), (5, 6, 4), (5, 6, 5), (54, 6, 4), (54, 6, 5), (43, 4, 4), (43, 4, 5), (3, 4, 4), (3, 4, 5), (62, 4, 4), (63, 6, 4), (63, 6, 5)]
for name, lo, hi in (("pipe2 (3 blocks)", 480, 600), ("pipe3 (4 blocks)", 610, 730), ("pipe4 (4 blocks)", 790, 905)):
    m = valid & (x >= lo) & (x <= hi) & (pc >= 0)
    print(name, "pipe col bins:   " + " ".join(f"{c:4d}" for c in cols))
    print("   n                " + " ".join(f"{(m & (pc >= c) & (pc < c + 2)).sum():4d}" for c in cols))
    print("   base dq mean     " + " ".join(f"{dq[m & (pc >= c) & (pc < c + 2)].mean():+4.1f}" if (m & (pc >= c) & (pc < c + 2)).any() else "  . " for c in cols))
    for (ch, r, c6) in feats:
        vals = [f[m & (pc >= c) & (pc < c + 2)][:, ch, r, c6].mean() if (m & (pc >= c) & (pc < c + 2)).any() else np.nan for c in cols]
        if np.nanmax(vals) > 0.15: print(f"   ch{ch:2d} r{r} c{c6}        " + " ".join(f"{v:4.2f}" for v in vals))
