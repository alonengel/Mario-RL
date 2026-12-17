"""Picture sheet of the take-off-window decision of every post-pit-2 arrival (the ground decision with the detected first
Goomba 28-52 px ahead, or the nearest one), cropped around Mario and the pair, with call/ep/step, x, detected dc1, the
step-2 greedy and the main candidate's greedy. Also marks the detected Goomba centres (white tick at the bottom row).
Usage: python work/analysis/pairs/a24_window_sheet.py [CAND.npz]"""
import sys
import numpy as np
from pairlib import load, write_png, draw_text, short, HERE, ROOT, load_weights, qh, obs_for, S
from goomba import goombas

cand = load_weights(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "work/analysis/pairs/cand_pair122a.npz"))
ITEMS = [(2, 6, 213), (2, 6, 214), (2, 10, 238), (2, 11, 385), (2, 21, 201), (2, 26, 227), (3, 0, 162), (3, 2, 188),
         (3, 6, 172), (3, 13, 170), (3, 15, 224), (3, 23, 243), (0, 2, 385), (1, 5, 325), (2, 24, 328)]
tiles = []
for call, e, s in ITEMS:
    res, tr, z = load(call)
    i = int(np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0])
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    p = int(np.flatnonzero(c["rows"] == i)[0])
    qc, _ = qh(cand, obs_for(tr, np.array([i])))
    cam = int(z["camera_x"][i])
    xb = int(tr["x_before"][i])
    gs = goombas(tr["picture"][i], cam, z["mario_col_pred"][i])
    mc = int(round(z["mario_col_pred"][i]))
    c0 = max(0, min(84 - 44, mc - 8))
    im = tr["picture"][i][40:84, c0:c0 + 44].copy()
    for cx, nb, nd in gs:
        col = int(round((cx - cam + 0.5) / S - 0.5)) - c0
        if 0 <= col < 44:
            im[-1, col] = 255
    scale = 4
    im = np.kron(im, np.ones((scale, scale), np.uint8))
    lab = np.zeros((14, im.shape[1]), np.uint8)
    d1 = min([cx - xb - 8 for cx, _, _ in gs if cx - xb - 8 > -12], default=np.nan)
    draw_text(lab, 1, 1, f"{call} {e} s{s} {xb} d{d1:.0f}", 255, 1)
    draw_text(lab, 8, 1, f"{short(c['q'][p].argmax())} {short(qc[0].argmax())} {short(tr['action'][i])}{'*' if tr['random'][i] else ''}", 200, 1)
    tiles.append(np.concatenate([im, lab], 0))
cols = 5
h, w = tiles[0].shape
rows = (len(tiles) + cols - 1) // cols
out = np.full((rows * (h + 2), cols * (w + 2)), 60, np.uint8)
for k, t in enumerate(tiles):
    r, cc = divmod(k, cols)
    out[r * (h + 2):r * (h + 2) + h, cc * (w + 2):cc * (w + 2) + w] = t
write_png(HERE / "img" / "takeoff_window.png", out)
print("wrote img/takeoff_window.png; label line 2 = step-2 greedy, candidate greedy, recorded action")
