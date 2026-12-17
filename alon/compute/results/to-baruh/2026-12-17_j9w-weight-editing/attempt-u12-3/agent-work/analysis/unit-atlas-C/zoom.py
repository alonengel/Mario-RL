"""Zoomed crops (picture rows 24-84) of a unit's top rows with the per-row occlusion heat (red = occluding that 7x7 patch
lowers the pre-activation; intensity = fraction of the pre-activation removed, capped at 1) and blue for patches whose
occlusion raises it. Yellow tick = estimated Mario column. python zoom.py UNIT [top|weak] -> img/z<unit>_<set>.png"""
import json
import sys

import numpy as np

from alib import HERE, NAMES, UNITS, draw_text, grid, load_all, save_png

u = int(sys.argv[1])
which = sys.argv[2] if len(sys.argv) > 2 else "top"
S, R0 = 4, 24
d = load_all()
t, h, ep, x, qmax, pos, scr = d["t"], d["h"], d["ep"], d["x"], d["qmax"], d["pos"], d["scr_col"]
picks = json.loads((HERE / "picks.json").read_text())
pr = np.load(HERE / "probe.npz")
prow = list(pr["rows"])
ui = UNITS.index(u)
tiles = []
for r in picks[str(u)][which]:
    k = prow.index(r)
    base = pr["base"][k, ui]
    frac = (base - pr["occl"][k, :, ui]) / max(abs(base), 1e-3)
    pic = t["picture"][r].astype(np.float32)
    rgb = np.stack([pic] * 3, -1)
    for kk in range(144):
        gy, gx = divmod(kk, 12)
        v = float(np.clip(frac[kk], -1, 1))
        sl = (slice(gy * 7, gy * 7 + 7), slice(gx * 7, gx * 7 + 7))
        if v > 0.05:
            a = 0.75 * v
            rgb[sl] = rgb[sl] * (1 - a) + np.array([255, 0, 0]) * a
        elif v < -0.05:
            a = 0.75 * (-v)
            rgb[sl] = rgb[sl] * (1 - a) + np.array([0, 80, 255]) * a
    rgb = rgb[R0:].clip(0, 255).astype(np.uint8)
    im = np.repeat(np.repeat(rgb, S, 0), S, 1)
    c = int(np.clip(scr[r] * S, 0, im.shape[1] - 4))
    im[-8:, c:c + 4] = (255, 255, 0)
    lab = np.zeros((im.shape[0] + 28, im.shape[1], 3), np.uint8)
    lab[:im.shape[0]] = im
    draw_text(lab, im.shape[0] + 2, 2, f"e{ep[r]} p{pos[r]} x{x[r]} h{h[r, u]:.1f}", scale=2)
    draw_text(lab, im.shape[0] + 15, 2, f"{NAMES[t['action'][r]]} q{qmax[r]:.0f} best {frac.max():.2f}", scale=2)
    tiles.append(lab)
img = grid(tiles, cols=4)
save_png(HERE / "img" / f"z{u}_{which}.png", img)
print("saved", f"z{u}_{which}.png", img.shape)
