"""Moving-object (enemy) table for the pipe zone in calls 0-3. Same method as work/analysis/pipezone/p03_objects.py
(static panorama background with exact cameras from the state tables, |picture - background| > 22 outside Mario's box
and outside flashing pixels, grouped into column runs), but the panorama is built from the pictures of ALL calls 0-3
whose camera is in [CAM_LO, CAM_HI] (the pipe zone), and objects are only detected in rows with camera in that range.
Writes work/analysis/gap23/objs_CALL.npz for CALL = 0..3 (one entry per object: row, lcol, rcol, top, bottom, npx,
vmin, vmax, lx, rx; lx/rx are level x of the left/right edge).
Usage: python work/analysis/gap23/g01_objects.py"""
import time
import numpy as np
from g23lib import load, HERE, Panorama, R0, prev_index

T = 22.0
S = 256 / 84
CAM_LO, CAM_HI = 330, 900
t0 = time.time()
pics, cams, xlos, xhis, sel = [], [], [], [], []
off = 0
data = {}
for c_ in (0, 1, 2, 3):
    res, tr, z = load(c_)
    ep, st, xb = tr["episode"], tr["step"], tr["x_before"].astype(np.int64)
    cam = z["camera_x"].astype(np.int64)
    prev = prev_index(ep, st)
    hasp = prev >= 0
    xp = np.where(hasp, xb[np.maximum(prev, 0)], xb)
    key = ep * 10**9 + cam * 10**4 + xb
    _, u = np.unique(key, return_index=True)
    u = np.sort(u)
    u = u[(cam[u] >= CAM_LO - 100) & (cam[u] <= CAM_HI + 100)]
    pics.append(tr["picture"])
    cams.append(cam)
    xlos.append(np.minimum(xb, xp) - 10)
    xhis.append(np.maximum(xb, xp) + 26)
    sel.append(u + off)
    data[c_] = (res, tr, z, off)
    off += len(ep)
pic_all = np.concatenate(pics)
cam_all = np.concatenate(cams)
pano = Panorama(int(cam_all.max() + 400)).build(pic_all, cam_all, (np.concatenate(xlos), np.concatenate(xhis)),
                                               np.concatenate(sel))
print(f"panorama built from {sum(len(s) for s in sel)} pictures in {time.time()-t0:.1f}s", flush=True)

for call in (0, 1, 2, 3):
    res, tr, z, off = data[call]
    ep, st = tr["episode"], tr["step"]
    pic = tr["picture"]
    cam = z["camera_x"].astype(np.int64)
    n = len(ep)
    rows_i, lcol, rcol, rtop, rbot, npx, vmin, vmax, lx, rx = ([] for _ in range(10))
    bgs = {}
    for i in np.flatnonzero((cam >= CAM_LO) & (cam <= CAM_HI)):
        c = int(cam[i])
        if c not in bgs:
            if len(bgs) > 400:
                bgs.clear()
            bgs[c] = pano.background(c)
        bg, exact, unst = bgs[c]
        p = pic[i, R0:].astype(np.float64)
        d = np.abs(p - bg)
        obj = (d > T) & ~unst
        obj[:2] = False
        obj[73 - R0 + 1:] = False
        if z["found"][i]:
            mc = z["mario_col"][i]
            t, b = z["mario_row_top"][i] - R0, z["mario_row_bottom"][i] - R0
            obj[max(t - 2, 0):b + 2, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = False
        else:
            mc = z["mario_col_pred"][i]
            obj[:, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = False
        act = obj.sum(0) >= 2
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
    np.savez_compressed(HERE / f"objs_{call:03d}.npz", row=np.array(rows_i), lcol=np.array(lcol), rcol=np.array(rcol),
                        top=np.array(rtop), bottom=np.array(rbot), npx=np.array(npx), vmin=np.array(vmin),
                        vmax=np.array(vmax), lx=np.array(lx), rx=np.array(rx))
    print(f"call {call}: detected {len(rows_i)} objects in {time.time()-t0:.1f}s", flush=True)
