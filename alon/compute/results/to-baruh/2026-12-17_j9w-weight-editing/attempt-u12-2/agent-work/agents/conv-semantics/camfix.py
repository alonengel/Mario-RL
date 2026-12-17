"""Camera estimate corrected by pipe-rim landmarks in the picture.
Pipe rims: dark line ('@' < 100) of >= 8 px at row 55 (4-tile pipes 3,4: x 736, 912), row 61 (pipe 2: 608),
row 66/67 (pipe 1: 448). cam = pipe_x - left_col*256/84. Combined with the monotone model per episode."""
import numpy as np
from common import load, ME, ROOT

d = load(feat=False)
pic, ep, x = d["picture"], d["episode"], d["x_before"].astype(np.int64)
cam_model = d["cam"]
N = len(x)
RIMS = {55: [736, 912], 61: [608], 66: [448], 67: [448]}


def runs(row):
    dark = row < 100
    out, start = [], None
    for c in range(85):
        v = dark[c] if c < 84 else False
        if v and start is None:
            start = c
        if not v and start is not None:
            out.append((start, c - start))
            start = None
    return out


cam_obs = np.full(N, np.nan)
for i in range(N):
    p = pic[i].astype(np.int16)
    best = None
    for r, pxs in RIMS.items():
        for (c0, ln) in runs(p[r]):
            if ln < 8 or ln > 12:
                continue
            if c0 == 0 or c0 + ln >= 83:
                continue  # rim cut by the screen edge: position ambiguous
            left = c0 - 1  # the outline pixel left of the dark run
            for px in pxs:
                cand = px - left * 256.0 / 84.0
                if cand >= cam_model[i] - 8 and cand <= cam_model[i] + 60:
                    if best is None or abs(cand - cam_model[i]) < abs(best - cam_model[i]):
                        best = cand
    if best is not None:
        cam_obs[i] = best
# combine: per episode, cam = running max of (model, observed) (monotone camera)
cam = cam_model.astype(np.float64).copy()
for e in np.unique(ep):
    m = np.flatnonzero(ep == e)
    v = np.where(np.isnan(cam_obs[m]), cam_model[m], np.maximum(cam_obs[m], cam_model[m]))
    cam[m] = np.maximum.accumulate(v)
sx = x - cam
np.savez(ME / "camfix.npz", cam=cam, cam_obs=cam_obs, sx=sx)
has = ~np.isnan(cam_obs)
print("frames with a rim landmark:", has.sum(), "of", N)
dd = cam_obs[has] - cam_model[has]
print("observed - model camera (px): percentiles 0,10,50,90,99,100:", np.percentile(dd, [0, 10, 50, 90, 99, 100]).round(1))
print("states with corrected cam - model > 8 px:", int((cam - cam_model > 8).sum()))
for e in np.unique(ep):
    m = ep == e
    big = (cam - cam_model)[m]
    if big.max() > 8:
        print(f"  ep {e}: max correction {big.max():.0f}px, states corrected>8: {(big > 8).sum()}")
print("pinned (sx<=6): model", int((d['sx'] <= 6).sum()), " corrected", int((sx <= 6).sum()))
