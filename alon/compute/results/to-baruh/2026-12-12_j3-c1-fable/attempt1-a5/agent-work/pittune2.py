"""Tuning of channels at a grid row vs. RIGHT (far) edge column of the gap, pit 1 and pit 2 side by side.
python work/pittune2.py CALL ROW ch ch ..."""
import sys
import numpy as np

call, R = sys.argv[1], int(sys.argv[2])
chs = [int(v) for v in sys.argv[3:]]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
feat, valid = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7), Fz["valid"]
Pz = np.load(f"work/pit_{call}.npz")
left, right = Pz["left"], Pz["right"]
width = right - left + 1
nogap = valid & (left < 0)
for ch in chs:
    print(f"channel {ch} row {R}: no-gap frames: " + " ".join(f"c{c}:{(feat[nogap][:, ch, R, c] > 0.05).sum()}/{feat[nogap][:, ch, R, c].max():.2f}" for c in range(3, 7)))
    print("  right   | pit1: n    c3     c4     c5     c6   | pit2: n    c3     c4     c5     c6")
    for r0 in range(44, 84, 2):
        line = f"  {r0:2d}-{r0 + 1:2d}   |"
        for (w0, w1) in ((8, 10), (13, 15)):
            m = valid & (left >= 0) & (width >= w0) & (width <= w1) & (right >= r0) & (right < r0 + 2)
            if m.sum() < 2:
                line += "       --                              |"
                continue
            a = feat[m][:, ch, R, 3:7].mean(0)
            line += f" {m.sum():7d} " + " ".join(f"{v:6.2f}" for v in a) + " |"
        print(line)
