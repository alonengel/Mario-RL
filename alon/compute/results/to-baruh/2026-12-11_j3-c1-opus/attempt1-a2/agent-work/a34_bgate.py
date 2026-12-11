import numpy as np
Fs, Xs, Ft = [], [], []
for call in ("000", "001", "002"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fs.append(z["F"].astype(np.float32)); Xs.append(t["x_before"][idx]); Ft.append(np.load(f"work/feet_{call}.npy")[idx])
Fe = np.concatenate(Fs).reshape(-1, 64, 7, 7); x = np.concatenate(Xs); feet = np.concatenate(Ft)
c4, c5, c6 = Fe[:, 40, 6, 4], Fe[:, 40, 6, 5], Fe[:, 40, 6, 6]
G = Fe[:, 63, 4, 3] + Fe[:, 63, 4, 4]
for kg in (0, 4, 6, 8):
    B = np.maximum(c5 + c4 - 1.5 * c6 - 0.3 - kg * G, 0)
    print(f"k_g={kg}")
    for name, lo, hi in (("pit1 1040-1104", 1040, 1104), ("pit2 1320-1376", 1320, 1376)):
        zone = (x >= lo) & (x <= hi)
        s = []
        for lab, m in (("gnd", feet >= 70), ("low", (feet >= 64) & (feet < 70)), ("mid", (feet >= 55) & (feet < 64)), ("high", feet < 55)):
            mm = zone & m
            s.append(f"{lab}: mean {B[mm].mean():.2f} frac>0.1 {np.mean(B[mm]>0.1):.2f}")
        print(f"   {name}: " + " | ".join(s))
