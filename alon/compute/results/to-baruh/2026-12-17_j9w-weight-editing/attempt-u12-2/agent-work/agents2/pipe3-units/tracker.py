"""Mario height tracker for calls 000-002 (region x 400..1000).

Re-implements the round-1 pipe3 estimator (work/agents/pipe3/mario_y.py: topmost dark (<128) non-pipe pixel in Mario's
column band; height = (72.8 - (head + 5.6)) * 240/84) with one change: the camera is corrected with pipe-rim landmarks
(as in work/agents/conv-semantics/camfix.py) instead of only cummax(x - 112), so it also works on calls 001/002.
Writes track{CALL}.npz: cam, mcol, head, height (nan where unknown).
python tracker.py CALL
"""
import sys

import numpy as np

from common import ME, load_call

SKY = 137
ROWPX = 240.0 / 84.0
COLPX = 256.0 / 84.0
GROUND = 72.8
RIMS = {55: [736, 912], 61: [608], 66: [448], 67: [448]}


def pipes(p):
    """(lip_left_col, lip_right_col, top_row, body_left, body_right) of pipes visible in picture p (from mario_y.py)."""
    blk = p[62:71].astype(np.int16)
    nonsky = np.abs(blk - SKY) > 2
    uniform = (blk.max(0) - blk.min(0)) <= 3
    body = nonsky.all(0) & uniform
    out = []
    c = 0
    while c < 84:
        if body[c]:
            c0 = c
            while c < 84 and (body[c] or (c + 1 < 84 and body[c + 1])):
                c += 1
            c1 = c - 1
            if c1 - c0 + 1 >= 6 or (c0 == 0 and c1 - c0 + 1 >= 2) or (c1 == 83 and c1 - c0 + 1 >= 2):
                tops = []
                for cc in range(c0, c1 + 1):
                    rr = 62
                    while rr > 20 and abs(int(p[rr - 1, cc]) - SKY) > 2:
                        rr -= 1
                    tops.append(rr)
                r = int(np.floor(np.median(tops)))
                lr = min(r + 2, 71)
                l0 = c0
                while l0 > 0 and l0 > c0 - 2 and abs(int(p[lr, l0 - 1]) - SKY) > 2:
                    l0 -= 1
                l1 = c1
                while l1 < 83 and l1 < c1 + 2 and abs(int(p[lr, l1 + 1]) - SKY) > 2:
                    l1 += 1
                out.append((l0, l1, r, c0, c1))
        else:
            c += 1
    return out


def mario_head(p, mc):
    pp = pipes(p)
    c0 = max(int(np.floor(mc)) - 1, 0)
    c1 = min(int(np.ceil(mc)) + 5, 83)
    if c0 > c1:
        return np.nan
    mask = p[28:73, c0:c1 + 1].astype(np.int16) < 128
    for (l0, l1, top, b0, b1) in pp:
        lo, hi = max(min(l0, b1 - 11) - 1, c0), min(max(l1, b0 + 11) + 1, c1)
        if lo <= hi:
            mask[max(top - 1 - 28, 0):max(top + 7 - 28, 0), lo - c0:hi - c0 + 1] = False
        lo, hi = max(b0 - 1, c0), min(b1 + 1, c1)
        if lo <= hi:
            mask[max(top + 7 - 28, 0):, lo - c0:hi - c0 + 1] = False
    rows = np.flatnonzero(mask.any(1))
    return rows[0] + 28 if len(rows) else np.nan


def rim_runs(row):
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


def camera(pic, x, ep):
    N = len(x)
    model = np.zeros(N)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        model[m] = np.maximum(0, np.maximum.accumulate(x[m].astype(float)) - 112)
    obs = np.full(N, np.nan)
    for i in range(N):
        p = pic[i].astype(np.int16)
        best = None
        for r, pxs in RIMS.items():
            for (c0, ln) in rim_runs(p[r]):
                if ln < 8 or ln > 12 or c0 == 0 or c0 + ln >= 83:
                    continue
                left = c0 - 1
                for px in pxs:
                    cand = px - left * COLPX
                    if model[i] - 8 <= cand <= model[i] + 60:
                        if best is None or abs(cand - model[i]) < abs(best - model[i]):
                            best = cand
        if best is not None:
            obs[i] = best
    cam = model.copy()
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        v = np.where(np.isnan(obs[m]), model[m], np.maximum(obs[m], model[m]))
        cam[m] = np.maximum.accumulate(v)
    return cam, obs


def main():
    c = int(sys.argv[1])
    d = load_call(c, feat=False)
    ep, x, pic = d["episode"], d["x_before"].astype(int), d["picture"]
    cam, obs = camera(pic, x, ep)
    N = len(x)
    head = np.full(N, np.nan)
    mcol = (x - cam) / COLPX
    for i in np.flatnonzero((x >= 400) & (x <= 1000)):
        head[i] = mario_head(pic[i], mcol[i])
    height = (GROUND - (head + 5.6)) * ROWPX
    np.savez(ME / f"track{c:03d}.npz", cam=cam, cam_obs=obs, mcol=mcol, head=head, height=height)
    print(f"call {c}: rim landmark frames {np.isfinite(obs).sum()} / {N}; heights {np.isfinite(head).sum()}")


if __name__ == "__main__":
    main()
