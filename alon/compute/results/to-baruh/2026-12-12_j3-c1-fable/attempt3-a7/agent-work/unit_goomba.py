import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]
Hs, Gs, xs, sts = [], [], [], []
for call in calls:
    t = np.load(f"log/calls/{call:03d}/trace.npz")
    Hs.append(t["hidden"].astype(np.float32)); Gs.append(np.load(f"work/goomba_{call:03d}.npy")); xs.append(t["x_before"])
    f = np.load(f"work/feats_{call:03d}.npz"); sts.append(f["mrow"])
H = np.concatenate(Hs); G = np.concatenate(Gs); xb = np.concatenate(xs); mrow = np.concatenate(sts)
w = dict(np.load("base.npz")); dW = w["9.weight"][1] - w["9.weight"][0]
ng = (G >= 0).sum(1); g = G[:, 0]
units = [376,375,448,416,362,196,374,442,483,277,342,170,244,13,205,398,5,485,290,489,122,172,67]
bins = [(40,46),(46,50),(50,54),(54,58),(58,62),(62,66),(66,72),(72,84)]
ground = mrow < 0
print("mean contribution (hidden*diff) by nearest-goomba column, Mario at ground level (not detected in air); last col = no goomba")
print("unit  diff | " + " ".join(f"{a}-{b}" for a, b in bins) + " | none")
for h in units:
    c = H[:, h] * dW[h]
    row = []
    for a, b in bins:
        m = (ng >= 1) & (g >= a) & (g < b) & ground
        row.append(c[m].mean() if m.sum() > 10 else np.nan)
    print(f"{h:4d} {dW[h]:+5.2f} | " + " ".join(f"{v:+5.2f}" for v in row) + f" | {c[(ng == 0) & ground].mean():+5.2f}")
print("n frames per bin:", [int(((ng >= 1) & (g >= a) & (g < b) & ground).sum()) for a, b in bins])
