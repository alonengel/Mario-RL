"""Where does the jump of pre139 under a +2/+3 column scene shift in gap 3-4 / pipe 4 come from?
Per-cell contribution of the 7x7 grid to pre139 (sum over the 64 channels of weight * feature), original vs shifted,
for GAP34/P4 rows; plus recorded GAP34/P4 rows sorted by Mario's screen x (is a far-right Mario the trigger?).
Writes img/u139_shift_examples.png (original | +2 | +3 newest frames, 3 rows of examples).
Usage: python work/analysis/critic/c08_u139_cells.py"""
import numpy as np

from crlib import HERE, load, nets, obs_for, features, ZNAMES, shift_cols, write_png, montage

w = nets()["try2"]
W139 = w["7.weight"][139].astype(np.float64).reshape(64, 7, 7)
b139 = float(w["7.bias"][139])
D = {c: load(c) for c in (0, 1, 2, 3)}

zs = [ZNAMES.index("GAP34"), ZNAMES.index("P4")]
rows = []
for c, d in D.items():
    if c == 0:
        continue  # call 0 GAP34 is dominated by the stuck trap at x 812
    idx = np.flatnonzero(np.isin(d["zone"], zs) & ~d["stuck_q"])
    rows += [(c, i) for i in idx]
obs = np.stack([obs_for(D[c]["tr"], D[c]["rows"][i:i + 1])[0] for c, i in rows])
sx = np.array([D[c]["mario_screen_x"][i] for c, i in rows])
xb = np.array([D[c]["x_before"][i] for c, i in rows])
cam = np.array([D[c]["camera_x"][i] for c, i in rows])
f0 = features(w, obs).astype(np.float64).reshape(-1, 64, 7, 7)
cell0 = (f0 * W139[None]).sum(1)
p0 = cell0.sum((1, 2)) + b139
print(f"calls 1-3 GAP34/P4 non-stuck rows: {len(rows)}; pre139 max {p0.max():.2f}")
print("recorded pre139 by Mario screen x bin (screen px):")
for lo, hi in ((0, 100), (100, 112), (112, 116), (116, 120), (120, 124), (124, 128), (128, 140)):
    m = (sx >= lo) & (sx < hi)
    if m.any():
        print(f"  {lo:3d}-{hi:3d}: n {m.sum():4d} pre139 median {np.median(p0[m]):6.2f} max {p0[m].max():6.2f}")
for s in (2, 3):
    fs = features(w, shift_cols(obs, s, keep_rows=12)).astype(np.float64).reshape(-1, 64, 7, 7)
    cell = (fs * W139[None]).sum(1)
    ps = cell.sum((1, 2)) + b139
    m = ps > 12
    print(f"\nscene shift +{s}: rows with pre139 > 12: {m.sum()} of {len(rows)}")
    dcell = (cell - cell0)[m].mean(0)
    print("  mean per-cell change of the contribution (rows = grid rows 0..6, cols 0..6):")
    for r in range(7):
        print("   " + " ".join(f"{v:6.2f}" for v in dcell[r]))
    print("  share of fired rows by Mario screen x bin:")
    for lo, hi in ((0, 100), (100, 112), (112, 116), (116, 120), (120, 124), (124, 128), (128, 140)):
        mm = (sx >= lo) & (sx < hi)
        if mm.any():
            print(f"    {lo:3d}-{hi:3d}: {(m & mm).sum()}/{mm.sum()}")
    if s == 2:
        ex = np.flatnonzero(m)[np.argsort(-ps[m])][:3]
        imgs = []
        for i in ex:
            c, k = rows[i]
            print(f"  example c{c} ep{D[c]['episode'][k]} s{D[c]['step'][k]} x{xb[i]} cam {cam[i]} screen x {sx[i]} "
                  f"pre139 {p0[i]:.2f} -> {ps[i]:.2f}")
            imgs += [obs[i, 3], shift_cols(obs[i:i + 1], 2, keep_rows=12)[0, 3], shift_cols(obs[i:i + 1], 3,
                                                                                            keep_rows=12)[0, 3]]
        write_png(HERE / "img" / "u139_shift_examples.png", montage(imgs, cols=3, scale=3))
