"""Specificity of gap channels: where do they fire on frames WITHOUT a gap in the ground?
python work/gapspec.py CALL ch ch ..."""
import sys
import numpy as np
call = sys.argv[1]
chs = [int(v) for v in sys.argv[2:]]
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
Z = np.load(f"work/pit_{call}.npz")
feat = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7)
valid = Fz["valid"]
xb = t["x_before"]
nogap = valid & (Z["left"] < 0)
gap = valid & (Z["left"] >= 0)
for ch in chs:
    print(f"channel {ch}, grid row 6:")
    for c in range(7):
        a = feat[:, ch, 6, c]
        on = nogap & (a > 0.05)
        xs, cnt = np.unique(xb[on] // 40 * 40, return_counts=True)
        print(f"  col {c}: gap frames mean {a[gap].mean():.3f} max {a[gap].max():.2f} | no-gap frames active {on.sum():4d} max {a[nogap].max():.2f}  at x: "
              + " ".join(f"{x}:{n}" for x, n in zip(xs, cnt)))
