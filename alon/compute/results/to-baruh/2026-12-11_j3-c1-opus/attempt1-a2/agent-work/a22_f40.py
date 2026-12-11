import numpy as np, sys
t = dict(np.load("log/calls/000/trace.npz"))
z = np.load("work/feats_000.npz"); idx = z["idx"]; Fe = z["F"].astype(np.float32).reshape(-1, 64, 7, 7)
x = t["x_before"][idx]; feet = np.load("work/feet_000.npy")[idx]
ch = int(sys.argv[1]); r = int(sys.argv[2]); step = int(sys.argv[3]) if len(sys.argv) > 3 else 50
lo = int(sys.argv[4]) if len(sys.argv) > 4 else 0; hi = int(sys.argv[5]) if len(sys.argv) > 5 else 3200
ground = feet >= 70; air = feet <= 67
print(f"ch{ch} row{r}: mean per x-bin, cols 0..6   [ground] / [air]")
for b in range(lo, hi, step):
    g = ground & (x >= b) & (x < b + step); a = air & (x >= b) & (x < b + step)
    if g.sum() + a.sum() == 0: continue
    gs = " ".join(f"{v:4.2f}" for v in Fe[g, ch, r, :].mean(0)) if g.sum() else " " * 34
    as_ = " ".join(f"{v:4.2f}" for v in Fe[a, ch, r, :].mean(0)) if a.sum() else ""
    print(f"{b:5d} g{g.sum():3d}: {gs} | a{a.sum():3d}: {as_}")
