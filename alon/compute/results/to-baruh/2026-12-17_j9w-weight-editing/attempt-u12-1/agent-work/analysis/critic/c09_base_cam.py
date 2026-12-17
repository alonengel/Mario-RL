"""Pipe-4 / pipe-3 base: camera values seen in the recorded data and pre139 / pre367 / pre37 / pre189 / pre153 there,
plus a fine camera-shift scan (scene shifts of k columns, k = -3..+3, i.e. camera -9..+9 screen px) of every recorded
base row of calls 1-3: which shifts make the step-2 copies fire.
Usage: python work/analysis/critic/c09_base_cam.py"""
import numpy as np

from crlib import load, nets, obs_for, features, shift_cols, COPIES

w = nets()["try2"]
SRC = [153, 367, 189, 37, 139]
Wsrc = w["7.weight"][SRC].astype(np.float64)
bsrc = w["7.bias"][SRC].astype(np.float64)
TH = {153: 12.0, 367: 6.0, 189: 20.0, 37: 16.5, 139: 12.0}
D = {c: load(c) for c in (1, 2, 3)}
for name, lo, hi in (("pipe-3 base", 714, 724), ("pipe-4 base", 888, 899)):
    rows = []
    for c, d in D.items():
        m = (d["x_before"] >= lo) & (d["x_before"] < hi) & d["on_ground"].astype(bool)
        rows += [(c, i) for i in np.flatnonzero(m)]
    cam = np.array([D[c]["camera_x"][i] for c, i in rows])
    sx = np.array([D[c]["mario_screen_x"][i] for c, i in rows])
    pre = np.array([D[c]["pre2"][i, SRC] for c, i in rows])
    print(f"\n== {name}: {len(rows)} ground rows (calls 1-3); camera range {cam.min()}..{cam.max()}, "
          f"screen x q05/q50/q95 {np.quantile(sx, [.05, .5, .95])}")
    for lo2, hi2 in ((0, 108), (108, 114), (114, 118), (118, 122), (122, 126), (126, 140)):
        m = (sx >= lo2) & (sx < hi2)
        if m.any():
            print(f"   screen x {lo2}-{hi2}: n {m.sum():4d} max pre " +
                  " ".join(f"{u}:{pre[m, k].max():6.2f}" for k, u in enumerate(SRC)))
    obs = np.stack([obs_for(D[c]["tr"], D[c]["rows"][i:i + 1])[0] for c, i in rows])
    print("   camera shift scan (scene shift k columns = camera -3k px): rows firing per source unit")
    for k in (-3, -2, -1, 1, 2, 3):
        f = features(w, shift_cols(obs, k, keep_rows=12)).astype(np.float64)
        p = f @ Wsrc.T + bsrc
        newsx = sx + 3 * k
        print(f"   k {k:+d} (screen x {np.quantile(newsx, .05):.0f}..{np.quantile(newsx, .95):.0f}): " +
              " ".join(f"{u}>{TH[u]}: {(p[:, j] > TH[u]).sum():4d} (max {p[:, j].max():6.2f})"
                       for j, u in enumerate(SRC)))
