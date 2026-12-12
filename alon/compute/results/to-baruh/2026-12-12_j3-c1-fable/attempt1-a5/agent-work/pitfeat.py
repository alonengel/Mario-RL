"""Which conv3 channels (bottom rows of the 7x7 grid) respond to a gap in the ground, and where?
Pit position is read from the picture: columns where rows 76..83 are all sky (137)."""
import sys
import numpy as np

call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
feat, valid = Fz["feat"].astype(np.float32).reshape(-1, 64, 7, 7), Fz["valid"]
pic, xb, ep = t["picture"], t["x_before"], t["episode"]
n = len(pic)
sky = (pic[:, 76:84, :] == 137).all(1)  # (n, 84) True where the ground is missing
left = np.full(n, -1); right = np.full(n, -1)
for i in range(n):
    c = np.flatnonzero(sky[i])
    if len(c):
        left[i], right[i] = c[0], c[-1]
has = (left >= 0) & valid
print("frames with a gap visible:", has.sum(), " widths:", np.bincount((right - left + 1)[has])[:40])
np.savez("work/pit_%s.npz" % call, left=left, right=right)
center = (left + right) / 2.0
nopit = (left < 0) & valid
print("x range of gap frames:", np.unique(xb[has] // 100 * 100, return_counts=True))
# for row 6 and 5, each grid col: mean activation when the gap centre is inside the RF centre +-4 vs no gap at all
for r in (6, 5):
    print(f"--- grid row {r}")
    for c in range(7):
        rfc = 8 * c + 17.5
        inside = has & (np.abs(center - rfc) <= 4)
        if inside.sum() < 20:
            print(f"grid col {c}: only {inside.sum()} frames"); continue
        a = feat[inside][:, :, r, c].mean(0)
        b = feat[nopit][:, :, r, c].mean(0)
        s = feat[valid][:, :, r, c].std(0) + 1e-3
        z = (a - b) / s
        top = np.argsort(-z)[:8]
        print(f"grid col {c} (RF centre {rfc}, {inside.sum()} frames): " + "  ".join(f"ch{ch}:{a[ch]:.2f}/{b[ch]:.2f}" for ch in top))
