"""Moving-object table for the pipe zone in calls 4 and 5 (same method as gap23/g01_objects.py: static panorama background
with exact cameras from the state tables, |picture - background| > 22 outside Mario's box and outside flashing pixels,
grouped into column runs). The panorama is built from the pipe-zone pictures of ALL calls 0-5.
Then the gap-2-3 Goomba track per row (same rule as gap23/g04_goomba.py: the largest merged ground object, >= 5 px,
bottom row >= 69, top row >= 60, left edge in [628, 745]), with a direction (+1 right, -1 left, 0 unknown).
Writes work/analysis/gap23b/objs_CALL.npz and goomba_CALL.npz for CALL = 4, 5. For calls 0-3 the gap23 tables are used.
Usage: python work/analysis/gap23b/gb03_objects.py"""
import sys
import time
import numpy as np
from gblib import load, HERE, ROOT
from camlib import Panorama, R0, prev_index

sys.path.insert(0, str(ROOT / "work" / "analysis" / "gap23"))
from g02_dump import merged  # noqa: E402

T = 22.0
S = 256 / 84
CAM_LO, CAM_HI = 330, 900
t0 = time.time()
pics, cams, xlos, xhis, sel = [], [], [], [], []
off = 0
data = {}
for c_ in (0, 1, 2, 3, 4, 5):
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

for call in (4, 5):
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
    o = dict(row=np.array(rows_i), lcol=np.array(lcol), rcol=np.array(rcol), top=np.array(rtop), bottom=np.array(rbot),
             npx=np.array(npx), vmin=np.array(vmin), vmax=np.array(vmax), lx=np.array(lx), rx=np.array(rx))
    np.savez_compressed(HERE / f"objs_{call:03d}.npz", **o)
    print(f"call {call}: detected {len(rows_i)} objects in {time.time()-t0:.1f}s", flush=True)
    # Goomba track (gap23/g04 rule)
    lxg = np.full(n, np.nan)
    rxg = np.full(n, np.nan)
    topg = np.full(n, np.nan)
    npg = np.zeros(n)
    order = np.argsort(o["row"], kind="stable")
    rows_sorted = o["row"][order]
    starts = np.searchsorted(rows_sorted, np.arange(n))
    ends = np.searchsorted(rows_sorted, np.arange(n), side="right")
    for i in range(n):
        if starts[i] == ends[i]:
            continue
        k = order[starts[i]:ends[i]]
        best = None
        for t in merged(o, k):
            if t[4] >= 5 and t[3] >= 69 and t[2] >= 60 and 628 <= t[5] <= 745:
                if best is None or t[4] > best[4]:
                    best = t
        if best is not None:
            lxg[i], rxg[i], topg[i], npg[i] = best[5], best[6], best[2], best[4]
    dd = np.zeros(n, np.int8)
    for e in range(30):
        m = np.flatnonzero((ep == e) & ~np.isnan(lxg))
        for a in range(len(m)):
            i = m[a]
            for b in range(a - 1, -1, -1):
                j = m[b]
                if st[i] - st[j] >= 2:
                    ch = lxg[i] - lxg[j]
                    if abs(ch) >= 3 and st[i] - st[j] <= 6:
                        dd[i] = 1 if ch > 0 else -1
                    break
    np.savez_compressed(HERE / f"goomba_{call:03d}.npz", lx=lxg, rx=rxg, top=topg, npx=npg, dir=dd)
    xb = tr["x_before"]
    line = []
    for e in range(30):
        m = np.flatnonzero(ep == e)
        k = m[xb[m] >= 520]
        if len(k) == 0:
            continue
        i = k[0]
        cand = [j for j in range(i - 2, i + 3) if 0 <= j < n and ep[j] == e and not np.isnan(lxg[j])]
        if cand:
            j = min(cand, key=lambda j: abs(j - i))
            line.append(f"e{e}:x{xb[i]}/s{st[i]}->G{lxg[j]:.0f}{'+' if dd[j] > 0 else ('-' if dd[j] < 0 else '?')}({st[j]-st[i]:+d})")
        else:
            line.append(f"e{e}:x{xb[i]}/s{st[i]}->G?")
    print(f"call {call}: Goomba detected in {np.isfinite(lxg).sum()} rows")
    print("  Goomba at Mario's first x>=520: " + " ".join(line), flush=True)
