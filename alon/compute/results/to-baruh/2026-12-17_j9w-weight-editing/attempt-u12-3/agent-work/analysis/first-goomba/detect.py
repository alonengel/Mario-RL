"""Heuristic detectors on the recorded 84x84 pictures (validated visually on montages, see REPORT).

goomba_cols(pic): picture columns of Goombas standing on the ground (dark foot at rows 71-72 + bright eye at
    rows 69-71 nearby + brownish body above, sky-ish above the body).
mario_air(pic): (top, bottom, left, right, npix) of the Mario blob in the clean sky band (rows 34-62, cols 22-52;
    in x 150-400 that band only contains Mario and the ?/brick blocks, which are masked), or None.
    None = Mario's feet are below row ~62, i.e. on the ground or within ~1.5 tiles of it (or hidden).
    Ground line = row 72; brick-row bottom = row 56 (3 tiles above ground); brick-row top = row 50.
"""
import numpy as np

SKY = 137


def goomba_cols(pic):
    p = pic.astype(int)
    out = []
    c = 1
    while c < 83:
        foot = p[71:73, c].min()
        if foot < 72:
            lo, hi = max(0, c - 3), min(84, c + 4)
            eye = p[69:72, lo:hi].max()
            body = p[66:70, lo:hi].min()
            above = np.abs(p[60:64, lo:hi] - SKY).max()
            if eye >= 160 and body <= 118 and above <= 25:
                out.append(c)
                c += 5
                continue
        c += 1
    return out


def block_mask(p):
    """Blocks/bricks: bottom row 56 is a uniform ~122 run of >= 4 columns."""
    m = np.zeros_like(p, bool)
    row = (p[56] >= 118) & (p[56] <= 126)
    c = 0
    while c < 84:
        if row[c]:
            d = c
            while d < 84 and row[d]:
                d += 1
            if d - c >= 4:
                m[48:58, max(0, c - 2):min(84, d + 2)] = True
            c = d
        else:
            c += 1
    return m


def _components(mask):
    h, w = mask.shape
    lab = np.zeros((h, w), int)
    comps = []
    n = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not lab[y, x]:
                n += 1
                stack = [(y, x)]
                lab[y, x] = n
                pts = []
                while stack:
                    cy, cx = stack.pop()
                    pts.append((cy, cx))
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            yy, xx = cy + dy, cx + dx
                            if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                                lab[yy, xx] = n
                                stack.append((yy, xx))
                comps.append(np.array(pts))
    return comps


def mario_air(pic, c0=22, c1=52, r0=34, r1=63, thr=8):
    p = pic.astype(int)
    dev = np.abs(p - SKY) >= thr
    dev &= ~block_mask(p)
    keep = np.zeros_like(dev)
    keep[r0:r1, c0:c1] = True
    dev &= keep
    best = None
    for pts in _components(dev):
        if len(pts) < 5:
            continue
        if best is None or len(pts) > len(best):
            best = pts
    if best is None:
        return None
    ys, xs = best[:, 0], best[:, 1]
    return (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()), int(len(best)))
