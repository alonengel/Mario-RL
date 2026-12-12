import numpy as np, sys
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]
x = t["x_before"].astype(float); P = t["picture"]
# measure pipe left edge column directly: pipe body pixels are bright (>=170) striped columns in rows 60..70; use known world x and a per-frame offset estimate instead
PIPES = [(448, 2), (608, 3), (736, 4), (912, 4)]
MC = 39.6; S = 256 / 84
bins = np.arange(-12, 44, 4)
for row in (6, 5, 4):
    prof = np.zeros((64, len(bins) - 1)); cnt = np.zeros(len(bins) - 1)
    for (px, hgt) in PIPES:
        pl = MC + (px - x) / S
        for c in range(3, 7):
            rel = pl - 8 * c
            m = valid & (rel >= bins[0]) & (rel < bins[-1]) & (x < px - 20) & (x > px - 200)
            k = np.digitize(rel[m], bins) - 1
            np.add.at(prof.T, k, f[m][:, :, row, c]); np.add.at(cnt, k, 1)
    prof /= np.maximum(cnt, 1)
    far = valid & (x > 1000) & (x < 2300)                     # no pipes on screen there
    base = f[far][:, :, row, 3:7].mean((0, 2)); basef = (f[far][:, :, row, 3:7] > 0.1).mean((0, 2))
    score = prof.max(1) - 5 * base
    print("row", row, "rel bins", bins[:-1], "counts", cnt.astype(int))
    for ch in np.argsort(-score)[:7]:
        print(f"  ch{ch:2d} base(no pipe) mean {base[ch]:.3f} frac {basef[ch]:.3f} | profile {prof[ch]}")
