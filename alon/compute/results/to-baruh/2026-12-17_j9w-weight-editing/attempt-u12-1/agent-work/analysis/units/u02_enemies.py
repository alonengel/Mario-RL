"""Simple moving-object (enemy) detector for call 0, offline.

Background: the static panorama of work/analysis/state/camlib.py (same cameras as state_000.npz).
Residual |picture - background| (minus a noise floor) outside Mario's box; 4-connected blobs of significant
pixels are candidate objects. Kept as 'enemy' if the blob is 3..9 rows high, 3..9 columns wide, has >= 8
significant pixels, is not mostly near-white (score pop-ups, coins are small and bright), has mean grey 95..150 and < 30%
near-black pixels (flashing ? blocks are darker). Checked visually with u02b_check_enemies.py (img/enem_*.png).

Usage: python work/analysis/units/u02_enemies.py
Writes work/analysis/units/enemies_000.npz with per trace row:
  n_obj, e_dcol (nearest enemy centre column minus Mario's column; +ahead/-behind; NaN none),
  e_ahead_dcol (nearest enemy ahead, dcol>0, NaN none), e_ahead_bottom (its bottom row), e_ahead_w, e_behind_dcol,
  e_ahead_dy (enemy bottom row - Mario feet row; >0 enemy lower), and the blob list (obj_row, obj_*) for checks.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STATE = HERE.parent / "state"
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
sys.path.insert(0, str(STATE))
from util import load_call  # noqa: E402
from camlib import Panorama, R0, prev_index  # noqa: E402

t0 = time.time()
res, tr = load_call(0)
z = dict(np.load(STATE / "state_000.npz"))
ep, st, xb, pic = tr["episode"], tr["step"], tr["x_before"].astype(np.int64), tr["picture"]
cam = z["camera_x"]
n = len(ep)
prev = prev_index(ep, st)
hasp = prev >= 0
xp = np.where(hasp, xb[np.maximum(prev, 0)], xb)
excl = (np.minimum(xb, xp) - 10, np.maximum(xb, xp) + 26)
key = ep * 10**9 + cam * 10**4 + xb
_, u = np.unique(key, return_index=True)
pano = Panorama(int(cam.max() + 400)).build(pic, cam, excl, np.sort(u))
print(f"panorama {time.time()-t0:.1f}s")


NB = [(dr, dc) for dr in (-2, -1, 0, 1, 2) for dc in (-1, 0, 1) if (dr, dc) != (0, 0) and not (abs(dr) == 2 and dc != 0)]


def blobs(mask):
    """connected components (8-neighbours plus a 1-row vertical gap) of a boolean mask -> list of (rows, cols)."""
    seen = np.zeros_like(mask)
    out = []
    H, W = mask.shape
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        stack = [(r0, c0)]
        seen[r0, c0] = True
        rr, cc = [], []
        while stack:
            r, c = stack.pop()
            rr.append(r)
            cc.append(c)
            for dr, dc in NB:
                a, b = r + dr, c + dc
                if 0 <= a < H and 0 <= b < W and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        out.append((np.array(rr), np.array(cc)))
    return out


found = z["found"]
mtop, mbot, mcol, mpred = z["mario_row_top"], z["mario_row_bottom"], z["mario_col"], z["mario_col_pred"]
obj = []          # (row, centre col, top, bottom, width, npix, mean grey, frac dark<70, frac white>178, enemy flag)
bgs = {}
for i in range(n):
    c = int(cam[i])
    if c not in bgs:
        if len(bgs) > 400:
            bgs.clear()
        bgs[c] = pano.background(c)
    bg, exact, unst = bgs[c]
    p = pic[i, R0:].astype(np.float64)
    noise = np.where(exact, 8.0, 18.0)
    sig = (np.abs(p - bg) > noise + 8) & ~unst
    # Mario's box (generous); if not found, his predicted column band over all rows
    jc = mcol[i] if found[i] else mpred[i]
    c0, c1 = int(np.floor(jc - 4)), int(np.ceil(jc + 4)) + 1
    c0, c1 = max(c0, 0), min(c1, 84)
    if found[i]:
        r0, r1 = max(mtop[i] - R0 - 3, 0), min(mbot[i] - R0 + 3, 84 - R0)
        sig[r0:r1, c0:c1] = False
    else:
        sig[:, c0:c1] = False
    for rr, cc in blobs(sig):
        if len(rr) < 4:
            continue
        top, bot = rr.min() + R0, rr.max() + R0
        h, wdt = bot - top + 1, cc.max() - cc.min() + 1
        g = p[rr, cc]
        dark = float((g < 70).mean())
        white = float((g > 178).mean())
        # Goomba-like: grey 95..150 with few near-black pixels (the flashing ? blocks are darker)
        enemy = (3 <= h <= 9) and (3 <= wdt <= 9) and len(rr) >= 8 and white < 0.5 and dark < 0.3 and 95 <= g.mean() <= 150
        obj.append((i, float(cc.mean()), top, bot, wdt, len(rr), float(g.mean()), dark, white, enemy))
    if i % 2000 == 0:
        print(i, f"{time.time()-t0:.1f}s", flush=True)

obj = np.array(obj, dtype=np.float64)
print("objects", len(obj), "enemy-like", int(obj[:, 9].sum()), f"{time.time()-t0:.1f}s")
mario_c = np.where(found, mcol, mpred)
e_dcol = np.full(n, np.nan)
e_ahead = np.full(n, np.nan)
e_ahead_bot = np.full(n, np.nan)
e_ahead_w = np.full(n, np.nan)
e_behind = np.full(n, np.nan)
n_obj = np.zeros(n, np.int64)
en = obj[obj[:, 9] > 0]
for k in range(len(en)):
    i = int(en[k, 0])
    d = en[k, 1] - mario_c[i]
    n_obj[i] += 1
    if np.isnan(e_dcol[i]) or abs(d) < abs(e_dcol[i]):
        e_dcol[i] = d
    if d > 0 and (np.isnan(e_ahead[i]) or d < e_ahead[i]):
        e_ahead[i], e_ahead_bot[i], e_ahead_w[i] = d, en[k, 3], en[k, 4]
    if d <= 0 and (np.isnan(e_behind[i]) or d > e_behind[i]):
        e_behind[i] = d
e_ahead_dy = np.where(found, e_ahead_bot - mbot, np.nan)
np.savez(HERE / "enemies_000.npz", n_obj=n_obj, e_dcol=e_dcol, e_ahead_dcol=e_ahead, e_ahead_bottom=e_ahead_bot,
         e_ahead_w=e_ahead_w, e_behind_dcol=e_behind, e_ahead_dy=e_ahead_dy, obj=obj)
print("rows with >=1 enemy-like object:", (n_obj > 0).mean().round(3))
print("enemy ahead within 15 cols:", (e_ahead <= 15).mean().round(3), " within 8 cols:", (e_ahead <= 8).mean().round(3))
xs = xb[e_ahead <= 15]
print("x histogram of rows with an enemy ahead within 15 cols:",
      np.histogram(xs, bins=[0, 200, 280, 330, 450, 600, 640, 700, 740, 800, 900, 1000, 1300, 4000]))
print("enemy bottom rows (enemy-like objects):", np.bincount(en[:, 3].astype(int), minlength=84)[40:84])
print(f"done {time.time()-t0:.1f}s")
