"""Picture-based locator for Mario and ground goombas (heuristic, checked by eye on overlays).

Camera: prior = running max(x) - 112. Where a 4-tile pipe lip is visible (rows 53-54, about 11 cols wide), the camera
is taken from the lip edges (pipe 3 lip at level x 736-768, pipe 4 lip at 912-944), choosing the pipe whose implied
camera is closest to the prior; if the lip run is merged with Mario, the edge away from Mario is used. Otherwise
prior + the last measured correction of the episode. The camera is kept non-decreasing.
Mario's columns: (x - cam)/3.05 .. (x + 13 - cam)/3.05.
Mario's rows: in his columns (+-1), the 7-row window with the most 'sprite' pixels (|v-137|>6 and not hill fill 120)
that contains a skin pixel (143..178); pipe columns (below row 48) and goomba boxes are excluded.
Goombas: a run of bright pixels (>=168) in row 71 with row 70 not bright (<160) and a very dark pixel (<=62) in
row 72 within 3 cols; box = run start - 2 .. run start + 3.
Geometry: 1 col = 256/84 = 3.05 px; 1 row = 240/84 = 2.86 px; ground top = row 72 (feet height = (72 - bottom - 1) rows).
"""
import numpy as np

COLPX = 256 / 84
ROWPX = 240 / 84
SKY = 137
LIPS = (736, 912)


def goombas(p):
    p = p.astype(np.int16)
    out = []
    c = 0
    while c < 84:
        if p[71, c] >= 168 and p[70, c] < 160:
            c0 = c
            while c < 84 and p[71, c] >= 168 and p[70, c] < 160:
                c += 1
            lo, hi = max(0, c0 - 3), min(84, c + 3)
            if (p[72, lo:hi] <= 62).any():
                box = (c0 - 2, c0 + 3)
                if out and box[0] - out[-1][1] < 2:
                    continue
                out.append(box)
            continue
        c += 1
    return out


def lip_runs(p):
    """Runs of 4-tile pipe lips: rows 53-54 non-sky over >= 9 cols (or cut by the picture edge). (c0, c1) inclusive."""
    ns = np.abs(p[53:55].astype(np.int16) - SKY) > 3
    col = ns.sum(0) >= 1
    out = []
    c = 0
    while c < 84:
        if col[c]:
            c0 = c
            while c < 84 and col[c]:
                c += 1
            if c - c0 >= 9 or (c == 84 and c - c0 >= 3) or (c0 == 0 and c - c0 >= 3):
                out.append((c0, c - 1))
        else:
            c += 1
    return out


def pipe_mask(p):
    blk = p[55:71].astype(np.int16)
    uni = (blk.max(0) - blk.min(0)) <= 4
    nonsky = np.abs(blk[0] - SKY) > 3
    hillfill = np.abs(blk.mean(0) - 120) < 1.5
    body = uni & nonsky & ~hillfill
    keep = np.zeros(84, bool)
    c = 0
    while c < 84:
        if body[c]:
            c0 = c
            while c < 84 and body[c]:
                c += 1
            if c - c0 >= 4 and blk[:, c0:c].max() >= 175:
                keep[max(0, c0 - 2):min(84, c + 2)] = True
        else:
            c += 1
    return keep


def mario_rows(p, c0, c1, gbox):
    p = p.astype(np.int16)
    lo, hi = int(max(0, np.floor(c0) - 1)), int(min(84, np.ceil(c1) + 2))
    if hi <= lo:
        return None
    sub = p[:, lo:hi]
    spr = (np.abs(sub - SKY) > 6) & (np.abs(sub - 120) > 2)
    skin = (sub >= 143) & (sub <= 178)
    pm = pipe_mask(p)[lo:hi]
    spr[48:, pm] = False
    skin[48:, pm] = False
    for (l0, l1) in lip_runs(p):  # the lip (rows 49-56) is wider than the body
        a, b = max(lo, l0 - 1) - lo, min(hi, l1 + 2) - lo
        if b > a:
            spr[49:57, a:b] = False
            skin[49:57, a:b] = False
    for (g0, g1) in gbox:
        a, b = max(lo, g0) - lo, min(hi, g1 + 1) - lo
        if b > a:
            spr[64:73, a:b] = False
            skin[64:73, a:b] = False
    spr[:35] = False  # rows above 35 hold the HUD and the high brick rows (Mario is never that high here)
    skin[:35] = False
    spr[72:] = False
    skin[72:] = False
    best = None
    cnt = spr.sum(1)
    sk = skin.sum(1)
    for r0 in range(35, 66):
        n = cnt[r0:r0 + 7].sum()
        if sk[r0:r0 + 7].sum() == 0 or n == 0:
            continue
        if best is None or n > best[0]:
            best = (n, r0)
    if best is None:
        return None
    n, r0 = best
    rr = np.flatnonzero(cnt[r0:r0 + 7] > 0) + r0
    return int(rr[0]), int(rr[-1]), int(n)


def locate_episode(t, rows):
    x = t["x_before"][rows]
    prior = np.maximum(0, np.maximum.accumulate(x) - 112).astype(float)
    out = []
    corr = 0.0
    last = -1e9
    for k, i in enumerate(rows):
        p = t["picture"][i]
        g = goombas(p)
        cam = prior[k] + corr
        src = "prior"
        best = None
        for (c0, c1) in lip_runs(p):
            n = c1 - c0 + 1
            for L in LIPS:
                cl = L - c0 * COLPX  # from the lip's left edge
                cr = L + 32 - (c1 + 1) * COLPX  # from the lip's right edge
                if c0 == 0:
                    cands = [cr]
                elif c1 == 83:
                    cands = [cl]
                elif n <= 12:
                    cands = [0.5 * (cl + cr)]
                else:  # merged with Mario: use the edge away from Mario
                    cands = [cr] if x[k] < L + 16 else [cl]
                for c in cands:
                    if abs(c - prior[k]) < 30 and (best is None or abs(c - prior[k]) < abs(best - prior[k])):
                        best = c
        if best is not None:
            cam, src = best, "lip"
            corr = best - prior[k]
        cam = max(cam, last)  # the camera never moves left
        last = cam
        mc0 = (x[k] - cam) / COLPX
        mc1 = (x[k] + 13 - cam) / COLPX
        mr = mario_rows(p, mc0, mc1, g)
        out.append({"i": int(i), "g": g, "cam": cam, "src": src, "mc": (mc0, mc1), "mr": mr})
    return out


def summary(L):
    """gap (px) from Mario's right edge to the nearest goomba box ahead (left edge), feet height (px)."""
    mc0, mc1 = L["mc"]
    ahead = [(g0 - mc1) * COLPX for g0, g1 in L["g"] if g1 >= mc0]
    gap = min(ahead) if ahead else np.nan
    feet = (72 - L["mr"][1] - 1) * ROWPX if L["mr"] is not None else np.nan
    return gap, feet
