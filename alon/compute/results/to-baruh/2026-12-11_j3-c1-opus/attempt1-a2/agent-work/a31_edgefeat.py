import numpy as np, sys
# pooled ground states from calls 000 and 001; feature response vs distance to near edge, both pits
Fs, Xs, Ft = [], [], []
for call in ("000", "001"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Xs.append(t["x_before"][idx]); Ft.append(np.load(f"work/feet_{call}.npy")[idx])
Fe = np.concatenate(Fs).reshape(-1, 64, 7, 7); x = np.concatenate(Xs); feet = np.concatenate(Ft)
ground = feet >= 69
chs = [int(c) for c in sys.argv[1].split(",")]; r = int(sys.argv[2])
for ch in chs:
    print(f"ch{ch} row{r} (ground): distance -> cols 0..6   [pit1 | pit2]")
    for dist in range(98, 0, -7):
        out = []
        for edge in (1108, 1378):
            xs = edge - dist; m = ground & (x > xs - 4) & (x <= xs + 3)
            out.append((" ".join(f"{v:4.2f}" for v in Fe[m, ch, r, :].mean(0)) if m.sum() else " " * 34) + f" n{m.sum():2d}")
        print(f"  d={dist:3d}: {out[0]} | {out[1]}")
