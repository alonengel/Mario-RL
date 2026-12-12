import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/002/trace.npz"); zf = np.load("work/feats_002.npz")
F = zf["f"]; valid = zf["valid"]
ep = t["episode"]; P = t["picture"].astype(np.int32)
icon = P[:, 9, 29]
m = np.flatnonzero(ep == 5)[:60]
print("icon pixel (9,29) over 60 consecutive decisions of ep 5:")
print(" ".join(str(v) for v in icon[m]))
print("icon (9,30):", " ".join(str(v) for v in P[m, 9, 30]))
vals, cnt = np.unique(icon, return_counts=True)
print("value histogram:", dict(zip(vals.tolist(), cnt.tolist())))
dark = icon < 100
print("dark fraction", dark.mean())
# correlation of each feature with dark indicator
Fv = F[valid]; dv = dark[valid].astype(np.float32)
mu_d = Fv[dv == 1].mean(0); mu_b = Fv[dv == 0].mean(0)
fd = (Fv[dv == 1] > 0.05).mean(0); fb = (Fv[dv == 0] > 0.05).mean(0)
sc = fd - fb
for name, order in (("ON when dark", np.argsort(-sc)[:8]), ("ON when bright", np.argsort(sc)[:8])):
    print(name)
    for i in order:
        ch, r, c = i // 49, (i % 49) // 7, i % 7
        print(f"  ch{ch:2d} r{r} c{c}: dark frac {fd[i]:.2f} mean {mu_d[i]:.2f} | bright frac {fb[i]:.2f} mean {mu_b[i]:.2f}")
