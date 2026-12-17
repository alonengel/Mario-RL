"""Moving objects (Goombas, Koopa, score pop-ups, debris) in the late level, calls 0 and 1.

The camera-correlated Goombas (they spawn at the same camera in every game) leak into a mean panorama, so here the
static scene is a robust SKY MAP instead: for every (picture row, level x) the share of recorded samples (both calls,
Mario's window excluded) whose grey is within 8 of the sky value 137. Static sky = share >= 0.5 (dilated by 2 px
horizontally and 1 row vertically). Object pixels = |picture - 137| > 22 on static sky, outside Mario's box
(state table; predicted column band if Mario was not found). 8-connected components with >= 4 pixels.
Level x of a component edge = camera + col * 256/84. Goombas in front of hills/bushes/blocks are only partly seen.
Writes objects_CALL.npz (one entry per component, rows with camera >= 850) and skymap.npz.
Usage: python work/analysis/late/l05_objects.py"""
import numpy as np
from latelib import load, HERE, R0, S, XJ, prev_index

SKY, T = 137.0, 22.0
CAM_MIN = 850
data = {}
L = 2400
cnt = np.zeros((84, L), np.int32)
sky = np.zeros((84, L), np.int32)
for call in (0, 1):
    res, tr, z = load(call)
    cam = z["camera_x"].astype(np.int64)
    xb = tr["x_before"].astype(np.int64)
    prev = prev_index(tr["episode"], tr["step"])
    xp = np.where(prev >= 0, xb[np.maximum(prev, 0)], xb)
    rows = np.flatnonzero(cam >= CAM_MIN - 300)
    data[call] = (res, tr, z, cam)
    for i in rows:
        X = np.rint(cam[i] + XJ).astype(int)
        keep = (X < min(xb[i], xp[i]) - 10) | (X > max(xb[i], xp[i]) + 26)
        v = tr["picture"][i].astype(np.float64)
        ok = np.abs(v - SKY) <= 8
        cnt[:, X[keep]] += 1
        sky[:, X[keep]] += ok[:, keep]
share = np.where(cnt > 0, sky / np.maximum(cnt, 1), np.nan)
static_sky = share >= 0.5
# dilate the non-sky (static structure) mask
nonsky = ~static_sky
d = nonsky.copy()
for dx in (-2, -1, 1, 2):
    d |= np.roll(nonsky, dx, axis=1)
for dr in (-1, 1):
    d |= np.roll(d, dr, axis=0)
static_sky = ~d
np.savez_compressed(HERE / "skymap.npz", share=share, cnt=cnt, static_sky=static_sky)


def components(mask):
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    H, W = mask.shape
    for r0, c0 in zip(*np.nonzero(mask)):
        if lab[r0, c0]:
            continue
        n += 1
        stack = [(r0, c0)]
        lab[r0, c0] = n
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not lab[rr, cc]:
                        lab[rr, cc] = n
                        stack.append((rr, cc))
    return lab, n


for call in (0, 1):
    res, tr, z, cam = data[call]
    rows = np.flatnonzero(cam >= CAM_MIN)
    out = {k: [] for k in ("row", "ep", "step", "lcol", "rcol", "top", "bottom", "npx", "grey", "lx", "rx", "dark", "bright")}
    for i in rows:
        X = np.rint(cam[i] + XJ).astype(int)
        p = tr["picture"][i].astype(np.float64)
        ss = static_sky[:, X]
        obj = (np.abs(p - SKY) > T) & ss
        obj[:R0 + 2] = False
        if z["found"][i]:
            mc = z["mario_col"][i]
            t, b = z["mario_row_top"][i], z["mario_row_bottom"][i]
            obj[max(t - 2, 0):b + 3, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = False
        else:
            mc = z["mario_col_pred"][i]
            obj[:, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = False
        lab, n = components(obj)
        for k in range(1, n + 1):
            rr, cc = np.nonzero(lab == k)
            if len(rr) < 4:
                continue
            vals = p[rr, cc]
            out["row"].append(i)
            out["ep"].append(int(tr["episode"][i]))
            out["step"].append(int(tr["step"][i]))
            out["lcol"].append(cc.min())
            out["rcol"].append(cc.max())
            out["top"].append(rr.min())
            out["bottom"].append(rr.max())
            out["npx"].append(len(rr))
            out["grey"].append(vals.mean())
            out["dark"].append(int((vals < 60).sum()))
            out["bright"].append(int((vals > 200).sum()))
            out["lx"].append(cam[i] + cc.min() * S)
            out["rx"].append(cam[i] + (cc.max() + 1) * S)
    np.savez_compressed(HERE / f"objects_{call:03d}.npz", **{k: np.array(v) for k, v in out.items()})
    print(f"call {call}: {len(rows)} rows, {len(out['row'])} objects")
