"""Detect moving objects other than Mario (enemies, mostly Goombas) in every recorded picture of call 0.

Background: the static-level panorama of work/analysis/state/camlib.py, built with the exact cameras of the
state table (Mario's level-x window excluded, two-pass outlier rejection removes moving enemies).
Residual = picture - background (rows R0..83). Mario's detected box (state table) is masked.
Object pixels: |residual| > T outside unstable pixels (flashing ? blocks). Columns with >= 2 object pixels in
rows 14..73 are grouped into runs (gap <= 1); each run is an object: left/right column, top/bottom row, number
of pixels, darkest and brightest value. Level x of the object's left edge = camera + left_col * 256/84.

Writes work/analysis/enemies/enemies_000.npz with flat arrays (one entry per object) + row index.
Usage: python work/analysis/enemies/enemy_table.py
"""
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
sys.path.insert(0, str(HERE.parent / "state"))
from util import load_call  # noqa: E402
from camlib import Panorama, R0, prev_index  # noqa: E402

T = 22.0
S = 256 / 84
t0 = time.time()
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
ep, st, xb = tr["episode"], tr["step"], tr["x_before"].astype(np.int64)
pic = tr["picture"]
cam = z["camera_x"].astype(np.int64)
n = len(ep)
prev = prev_index(ep, st)
hasp = prev >= 0
xp = np.where(hasp, xb[np.maximum(prev, 0)], xb)
excl = (np.minimum(xb, xp) - 10, np.maximum(xb, xp) + 26)
key = ep * 10**9 + cam * 10**4 + xb
_, u = np.unique(key, return_index=True)
pano = Panorama(int(cam.max() + 400)).build(pic, cam, excl, np.sort(u))
print(f"panorama built {time.time()-t0:.1f}s", flush=True)

rows_i, lcol, rcol, rtop, rbot, npx, vmin, vmax, lx, rx = ([] for _ in range(10))
bgs = {}
for i in range(n):
    c = int(cam[i])
    if i > 0 and ep[i] != ep[i - 1]:
        bgs.clear()
    if c not in bgs:
        bgs[c] = pano.background(c)
    bg, exact, unst = bgs[c]
    p = pic[i, R0:].astype(np.float64)
    d = np.abs(p - bg)
    obj = (d > T) & ~unst
    obj[:2] = False                      # rows R0, R0+1: HUD bleed
    obj[73 - R0 + 1:] = False            # below row 73: ground (enemies stand on row <= 73)
    # mask Mario
    if z["found"][i]:
        mc = z["mario_col"][i]
        t, b = z["mario_row_top"][i] - R0, z["mario_row_bottom"][i] - R0
        obj[max(t - 2, 0):b + 2, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = False
    else:
        mc = z["mario_col_pred"][i]
        obj[:, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = False
    colcount = obj.sum(0)
    act = colcount >= 2
    j = 0
    while j < 84:
        if not act[j]:
            j += 1
            continue
        k = j
        while k + 1 < 84 and (act[k + 1] or (k + 2 < 84 and act[k + 2])):
            k += 1 if act[k + 1] else 2
        blk = obj[:, j:k + 1]
        rr = np.flatnonzero(blk.any(1))
        vals = p[:, j:k + 1][blk]
        rows_i.append(i)
        lcol.append(j)
        rcol.append(k)
        rtop.append(rr[0] + R0)
        rbot.append(rr[-1] + R0)
        npx.append(int(blk.sum()))
        vmin.append(float(vals.min()))
        vmax.append(float(vals.max()))
        lx.append(c + j * S)
        rx.append(c + (k + 1) * S)
        j = k + 1
print(f"detected {len(rows_i)} objects in {time.time()-t0:.1f}s", flush=True)
np.savez_compressed(HERE / "enemies_000.npz", row=np.array(rows_i), lcol=np.array(lcol), rcol=np.array(rcol),
                    top=np.array(rtop), bottom=np.array(rbot), npx=np.array(npx), vmin=np.array(vmin),
                    vmax=np.array(vmax), lx=np.array(lx), rx=np.array(rx))
np.savez_compressed(HERE / "pano_000.npz", g=pano.g, ph=pano.ph, phw=pano.phw, g_unst=pano.g_unst, ph_unst=pano.ph_unst)
