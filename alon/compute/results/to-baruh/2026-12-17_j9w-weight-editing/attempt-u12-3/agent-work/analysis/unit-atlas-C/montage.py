"""Per-unit montage PNGs: 12 top rows, 6 weak rows, and summary tiles. Writes img/u<unit>.png.
Tiles: picture x3; red box = 7x7 patch whose occlusion (sky grey, all 4 pictures) lowers the unit's pre-activation most,
orange = second, blue = patch whose occlusion raises it most; yellow tick at the bottom = estimated Mario screen column.
Label: e<episode> p<pos in episode> x<x_before> s<static/real pre-activation ratio>; h<activation> <action> q<Qmax>.
Summary row: mean picture of top-50 rows | mean occlusion drop (red) over the top-12 pictures | drive map 7x7
(W*(F_active - F_inactive), red +, blue -) | |W|*F_active mass map | x profile (mean act per 50-x bin, red share = stuck
rows) | centered W9 column (12 actions)."""
import json
import sys

import numpy as np

from alib import HERE, NAMES, UNITS, box, draw_text, gray_rgb, grid, heat_rgb, labelled, load_all, save_png

S = 3
TS = 84 * S
d = load_all()
t, h, ep, x, qmax, pos, scr = d["t"], d["h"], d["ep"], d["x"], d["qmax"], d["pos"], d["scr_col"]
stats = json.loads((HERE / "stats.json").read_text())
picks = json.loads((HERE / "picks.json").read_text())
pr = np.load(HERE / "probe.npz")
prow = list(pr["rows"])
W9 = d["w"]["9.weight"]
only = [int(a) for a in sys.argv[1:]] or UNITS
(HERE / "img").mkdir(exist_ok=True)


def tile(r, ui, u):
    k = prow.index(r)
    base = pr["base"][k, ui]
    drop = base - pr["occl"][k, :, ui]  # (144,)
    im = gray_rgb(t["picture"][r], S)
    order = np.argsort(-drop)
    P = 7 * S
    if drop[order[0]] > 0:
        for j, col in ((1, (255, 160, 0)), (0, (255, 0, 0))):
            kk = order[j]
            if j == 1 and drop[kk] < 0.4 * drop[order[0]]:
                continue
            gy, gx = divmod(kk, 12)
            box(im, gy * P, gx * P, (gy + 1) * P, (gx + 1) * P, col, 2)
    kn = np.argmin(drop)
    if drop[kn] < -0.25 * max(abs(base), 1e-3):
        gy, gx = divmod(kn, 12)
        box(im, gy * P, gx * P, (gy + 1) * P, (gx + 1) * P, (0, 90, 255), 2)
    c = int(np.clip(scr[r] * S, 0, TS - 3))
    im[TS - 6:TS, c:c + 3] = (255, 255, 0)
    st = pr["static"][k, ui] / base if base > 1e-3 else 0
    a = t["action"][r]
    return labelled(im, [f"e{ep[r]} p{pos[r]} x{x[r]} s{st:.1f}",
                         f"h{h[r, u]:.1f} {NAMES[a]}{'*' if t['random'][r] else ''} q{qmax[r]:.0f}"])


def xprofile(o):
    im = np.full((TS, TS, 3), 25, np.uint8)
    xb = o["xbins"]
    nb = len(xb)
    bw = max(1, (TS - 4) // max(nb, 1))
    mx = max(b["mean"] for b in xb) + 1e-9
    for i, b in enumerate(xb):
        hh = int((TS - 40) * b["mean"] / mx)
        st = (b["mean_stuck"] or 0) * b["n_stuck"] / max(b["n"], 1)
        hs = int((TS - 40) * st / mx)
        x0 = 2 + i * bw
        im[TS - 20 - hh:TS - 20, x0:x0 + bw - 1] = (200, 200, 200)
        if hs > 0:
            im[TS - 20 - hs:TS - 20, x0:x0 + bw - 1] = (230, 40, 40)
        if b["bin"] % 500 == 0:
            im[TS - 20:TS - 14, x0:x0 + 1] = (255, 255, 0)
    draw_text(im, TS - 12, 2, "x 0  500 1000 1500", scale=1)
    draw_text(im, 2, 2, f"max mean {mx:.1f}", scale=2)
    return im


def w9bars(u):
    col = W9[:, u] - W9[:, u].mean()
    im = np.full((TS, TS, 3), 25, np.uint8)
    mid = TS // 2
    mx = np.abs(col).max() + 1e-9
    bw = (TS - 4) // 12
    for a in range(12):
        v = int((mid - 30) * col[a] / mx)
        x0 = 2 + a * bw
        if v >= 0:
            im[mid - v:mid, x0:x0 + bw - 2] = (60, 200, 60)
        else:
            im[mid:mid - v, x0:x0 + bw - 2] = (220, 50, 50)
        draw_text(im, TS - 24 + (a % 2) * 10, x0, NAMES[a][:5], scale=1)
    im[mid, :] = 120
    draw_text(im, 2, 2, f"W9c max {mx:.2f}", scale=2)
    return im


for u in only:
    ui = UNITS.index(u)
    o = stats[str(u)]
    pk = picks[str(u)]
    tiles = [tile(r, ui, u) for r in pk["top"]] + [tile(r, ui, u) for r in pk["weak"]]
    # summary tiles
    hu = h[d["rows"], u]
    top50 = d["rows"][np.argsort(-hu)[:50]]
    mp = t["picture"][top50].astype(np.float32).mean(0)
    s1 = gray_rgb(mp.astype(np.uint8), S)
    acc = np.zeros(144)
    for r in pk["top"]:
        k = prow.index(r)
        dr = pr["base"][k, ui] - pr["occl"][k, :, ui]
        acc += np.maximum(dr, 0) / (np.maximum(dr, 0).max() + 1e-9)
    acc /= len(pk["top"])
    mtop = t["picture"][pk["top"]].astype(np.float32).mean(0)
    s2 = gray_rgb(mtop.astype(np.uint8), S).astype(np.float32)
    heat = np.kron(acc.reshape(12, 12), np.ones((7 * S, 7 * S)))
    s2[..., 0] = s2[..., 0] * (1 - heat) + 255 * heat
    s2[..., 1] = s2[..., 1] * (1 - heat)
    s2[..., 2] = s2[..., 2] * (1 - heat)
    s2 = s2.astype(np.uint8)
    s3 = heat_rgb(np.array(o["drive"]), TS)
    s4 = heat_rgb(np.array(o["mass_act"]), TS, signed=False)
    s5 = xprofile(o)
    s6 = w9bars(u)
    summ = [labelled(s1, ["mean top50 pics", ""]), labelled(s2, ["occl drop top12", ""]),
            labelled(s3, ["drive act-inact", "red+ blue-"]), labelled(s4, ["mass |w|*F act", ""]),
            labelled(s5, ["x profile", "red=stuck rows"]), labelled(s6, ["W9 centered", ""])]
    img = grid(tiles[:12] + tiles[12:18] + summ, cols=6)
    # header
    hdr = np.zeros((26, img.shape[1], 3), np.uint8)
    draw_text(hdr, 4, 4, f"unit {u}  f_all {o['f_all']:.2f} low {o['f_low']:.2f} high {o['f_high']:.2f}  "
                         f"mean {o['mean_act']:.1f} max {o['max_act']:.1f}   rows 1-2 top, row 3 weak, row 4 summary", scale=2)
    save_png(HERE / "img" / f"u{u}.png", np.concatenate([hdr, img], 0))
    print("saved", u)
