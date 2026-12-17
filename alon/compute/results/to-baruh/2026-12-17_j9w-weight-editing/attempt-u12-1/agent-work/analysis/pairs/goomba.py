"""Ground-Goomba detector for the pictures (84x84 grey, camera known from the state table).

A walking Goomba on the ground shows, in the downscaled grey picture, a bright body/face (grey >= 150) in rows 70-72 and
dark feet (grey <= 60) in rows 71-73, within a few columns of each other (checked by eye on c2 e6 s212-s215,
c2 e21 s219, c2 e24 s325-s336: see img/). The bushes are bright but have no dark feet; the hill spots are dark but sit
at rows <= 69. Mario's own columns are ignored (+-3 columns around the predicted column).

goombas(pic, cam, mario_col) -> list of (centre level x, n_bright, n_dark), sorted by x.
"""
import numpy as np

S = 256 / 84


def goombas(pic, cam, mario_col=None, r_bright=(69, 73), r_dark=(71, 74), bright=150, dark=60):
    p = pic.astype(np.int16)
    b = (p[r_bright[0]:r_bright[1]] >= bright)
    d = (p[r_dark[0]:r_dark[1]] <= dark)
    bc = b.any(0)
    dc = d.any(0)
    if mario_col is not None and np.isfinite(mario_col):
        lo, hi = int(max(0, np.floor(mario_col - 3))), int(min(84, np.ceil(mario_col + 4)))
        bc[lo:hi] = False
        dc[lo:hi] = False
    out = []
    used = np.zeros(84, bool)
    cols = np.flatnonzero(bc)
    # cluster bright columns (gap <= 1)
    groups, cur = [], []
    for c in cols:
        if cur and c - cur[-1] > 1:
            groups.append(cur)
            cur = []
        cur.append(c)
    if cur:
        groups.append(cur)
    for g in groups:
        lo, hi = g[0] - 3, g[-1] + 3
        dd = [c for c in range(max(0, lo), min(84, hi + 1)) if dc[c] and not used[c]]
        if not dd:
            continue
        for c in dd:
            used[c] = True
        # centre: mean of bright and dark columns
        allc = np.array(list(g) + dd, float)
        cx = cam + (allc.mean() + 0.5) * S - 0.5
        out.append((float(cx), len(g), len(dd)))
    return sorted(out)
