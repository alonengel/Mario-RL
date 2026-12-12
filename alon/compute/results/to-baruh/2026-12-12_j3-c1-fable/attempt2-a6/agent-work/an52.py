import numpy as np, sys
sys.path.insert(0, "work")
from pipe_det import pipe_left
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "003"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]; P = t["picture"]; H = t["hidden"]
pc = np.full(len(x), -1)
for i in np.flatnonzero((x >= 470) & (x <= 905)): pc[i] = pipe_left(P[i], 44)
np.save("work/pipecol_003.npy", pc)
k2 = 2.5
base = dq - k2 * H[:, 2]            # remove my step-3 unit to see the underlying preference
cols = list(range(54, 80, 2))
feats = [(7, 5, 5), (9, 5, 5), (22, 5, 6), (60, 5, 6), (9, 5, 6), (7, 5, 6), (63, 6, 5), (63, 6, 6), (22, 5, 5), (60, 5, 5), (62, 4, 5), (62, 4, 4), (3, 4, 6), (43, 4, 6), (5, 6, 6), (54, 6, 6)]
for name, lo, hi in (("pipe2", 470, 600), ("pipe3", 610, 730), ("pipe4", 790, 905)):
    m = valid & (x >= lo) & (x <= hi) & (pc >= 0)
    print(name, "pipe col bins:   " + " ".join(f"{c:4d}" for c in cols))
    print("   n                " + " ".join(f"{(m & (pc >= c) & (pc < c + 2)).sum():4d}" for c in cols))
    print("   dq w/o unit2     " + " ".join(f"{base[m & (pc >= c) & (pc < c + 2)].mean():+4.1f}" if (m & (pc >= c) & (pc < c + 2)).any() else "  . " for c in cols))
    print("   frac >0          " + " ".join(f"{np.mean(base[m & (pc >= c) & (pc < c + 2)] > 0):4.2f}" if (m & (pc >= c) & (pc < c + 2)).any() else "  . " for c in cols))
    for (ch, rr, c6) in feats:
        vals = [f[m & (pc >= c) & (pc < c + 2)][:, ch, rr, c6].mean() if (m & (pc >= c) & (pc < c + 2)).any() else np.nan for c in cols]
        if np.nanmax(vals) > 0.15: print(f"   ch{ch:2d} r{rr} c{c6}        " + " ".join(f"{v:4.2f}" for v in vals))
