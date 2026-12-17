"""Montages for the low-regime units: per unit one row with
 [3 top-activating frames overall (distinct episodes)] [3 typical active low frames (activation near median, random)]
 [3 top-activating frames among HIGH-regime rows (Qmax > 50)].
Crop: picture rows 24..84 (below the HUD), full width, upscaled x2. Printed legend lists ep/pos/x/Qmax/activation.
"""
import sys

import numpy as np

from lr_common import HERE, basic, regime

sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from png import montage, save_png, upscale  # noqa: E402

d = basic()
h, qmax, ep, pos, x = d["h"], d["qmax"], d["ep"], d["pos"], d["x"]
pics = d["t"]["picture"]
reg = regime(qmax)
rng = np.random.default_rng(0)


def top_distinct(score, mask, k):
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(-score[idx])]
    out, seen = [], set()
    for i in idx:
        if ep[i] in seen:
            continue
        out.append(i)
        seen.add(ep[i])
        if len(out) == k:
            break
    return out


def frame(i, mark=0):
    im = pics[i, 24:84].copy()
    if mark:
        im[:2, :] = 255 if mark == 1 else 0
    return upscale(im, 2)


for tag, units in (("A", [349, 367, 322, 432]), ("B", [137, 463, 379, 244])):
    imgs = []
    for u in units:
        a = h[:, u]
        tops = top_distinct(a, a > 0, 3)
        act_low = np.flatnonzero((reg == "low") & (a > 0))
        med = np.median(a[act_low])
        near = act_low[np.abs(a[act_low] - med) < 0.15 * med]
        typ = list(rng.choice(near, 3, replace=False)) if len(near) >= 3 else list(near)
        hi = top_distinct(a, (reg == "high") & (a > 0), 3)
        print(f"u{u}: top " + "; ".join(f"ep{ep[i]} pos{pos[i]} x{x[i]} Q{qmax[i]:.0f} h{a[i]:.1f}" for i in tops))
        print(f"      typical(low, median {med:.1f}) " + "; ".join(f"ep{ep[i]} pos{pos[i]} x{x[i]} Q{qmax[i]:.0f} h{a[i]:.1f}" for i in typ))
        print(f"      top-in-high " + "; ".join(f"ep{ep[i]} pos{pos[i]} x{x[i]} Q{qmax[i]:.0f} h{a[i]:.1f}" for i in hi))
        row = [frame(i, 1) for i in tops] + [frame(i, 0) for i in typ] + [frame(i, 2) for i in hi]
        while len(row) < 9:
            row.append(np.full_like(row[0], 255))
        imgs += row
    save_png(HERE / "img" / f"units_{tag}.png", montage(imgs, cols=9, fill=255))
    print("saved", f"img/units_{tag}.png", "(white bar = top overall, no bar = typical low, black bar = top in high regime)")
