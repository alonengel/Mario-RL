"""Mario detection: background-subtracted residual in the column band predicted from x_before and the camera.

Horizontal position is predicted (camera is exact, x_before is exact), so only the rows have to be found:
rows of the band where |picture - background| is significant are grouped into runs; the run that looks most
like Mario is chosen. Small Mario's grey levels stay within ~85..165 (red/brown darker than the sky 137, skin a bit
brighter); Goombas and score pop-ups contain near-black (<60) or near-white (>175) pixels, so those are penalised.
"""
import numpy as np

from camlib import R0, S, SKY as SKY_V

COL_OFF = -0.15     # calibrated on call 0: visual centre = left edge + 8 screen px - 0.15 picture columns
NOISE_EXACT = 6.0   # residual noise floor where the background is pixel-exact
NOISE_APPROX = 14.0  # ... where it comes from the smoothed (generic) panorama
ROW_T = 6.0         # minimum residual mass of a row (band sum) to count as an object row
MIN_MASS = 60.0     # minimum mass of the chosen run for found=True (scaled down at the left screen edge)
MAX_DY = 9          # max plausible change of the feet row between decisions (continuity)
GROUND_ROW = 73     # lowest feet row of Mario standing on the ground (screen y 208)


def predicted_col(sx, v):
    """centre column of Mario from his screen left edge sx = x_before - camera and last-frame speed v (px/frame)."""
    return (sx - v + 8 + 0.5) / S - 0.5 + COL_OFF


def visible_fraction(sx):
    """SMB hides sprites in the leftmost 8 screen px: fraction of Mario's 16 px that can be seen."""
    return float(np.clip((sx + 8) / 16.0, 0.0, 1.0))


def runs(active, gap=2):
    """list of (start, end) inclusive index runs of True, bridging gaps of <= gap False entries."""
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return []
    out, s, e = [], idx[0], idx[0]
    for k in idx[1:]:
        if k - e <= gap + 1:
            e = k
        else:
            out.append((s, e))
            s = e = k
    out.append((s, e))
    return out


def detect(pic, bg, exact, unst, jc, sx, prev_bottom=None):
    """pic: (84 - R0, 84) picture rows R0..83 (float); bg, exact, unst: background, its exactness mask and its
    unstable mask (flashing blocks; ignored), same shape. jc: predicted centre column; sx: screen x (left edge,
    screen px); prev_bottom: previous feet row or None.
    Returns dict(found, top, bottom, col, mass, dark, extreme, nruns, extended)."""
    out = dict(found=False, top=-1, bottom=-1, col=np.nan, mass=0.0, dark=0.0, extreme=0.0, nruns=0, extended=0)
    j0 = max(int(np.floor(jc - 2.5 + 0.5)), 0)
    j1 = min(int(np.floor(jc + 2.5 + 0.5)) + 1, 84)
    if j1 - j0 < 2:
        return out
    p = pic[:, j0:j1]
    d = p - bg[:, j0:j1]
    noise = np.where(exact[:, j0:j1], NOISE_EXACT, NOISE_APPROX)
    noise = np.where(unst[:, j0:j1], 1e3, noise)
    r = np.maximum(np.abs(d) - noise, 0)
    rowmass = r.sum(1)
    rr = runs(rowmass > ROW_T, gap=1)
    out["nruns"] = len(rr)
    if not rr:
        return out
    # tall runs (two objects on top of each other, e.g. Mario above a Goomba or a score pop-up above Mario):
    # also offer the two parts split at the weakest interior row
    extra = []
    for a, b in rr:
        if b - a + 1 > 8:
            # every interior local minimum of the row mass is a possible boundary between two objects
            for k in range(a + 3, b - 2):
                if rowmass[k] <= rowmass[k - 1] and rowmass[k] <= rowmass[k + 1]:
                    extra += [(a, k - 1), (k + 1, b), (a, k), (k, b)]
    cands = []
    for a, b in rr + extra:
        if b - a + 1 > 16 or b - a + 1 < 2:
            continue
        rm = r[a:b + 1]
        pm = p[a:b + 1]
        sig = rm > 0
        mass = float(rm.sum())
        dd = d[a:b + 1]
        dark = float((rm * ((dd < 0) & (pm >= 65) & (pm <= 140))).sum())
        # extreme = near-white pixel brighter than the background, or near-black pixel darker than it
        # (Mario partly covering a white bush gives bright pixels too, but darker than the bush)
        ext = sig & (((pm > 178) & (dd > 0)) | ((pm < 60) & (dd < 0)))
        extreme = float((rm * ext).sum())
        # evidence counted in pixels (independent of how bright the background is): Mario-coloured significant
        # pixels minus 4x near-black / near-white ones (Goomba eyes and feet, score pop-ups), height prior 6 rows
        n_mario = int((sig & (pm >= 70) & (pm <= 172)).sum())
        n_ext = int(ext.sum())
        # the column is predicted to ~0.3 columns: a run centred far from it is another object
        cc = float((rm.sum(0) * np.arange(j0, j1)).sum() / max(rm.sum(), 1e-6))
        score = n_mario - 4.0 * n_ext - 2.0 * abs((b - a + 1) - 6) - 6.0 * max(0.0, abs(cc - jc) - 1.0)
        cands.append(dict(a=a, b=b, mass=mass, dark=dark, extreme=extreme, score=score))
    if not cands:
        return out
    best = max(cands, key=lambda c: c["score"])
    if prev_bottom is not None and prev_bottom >= 0 and len(cands) > 1:
        # continuity only as a tie-breaker between comparable candidates
        near = [c for c in cands if abs(c["b"] + R0 - prev_bottom) <= MAX_DY and c["score"] >= best["score"] - 4]
        if near:
            best = max(near, key=lambda c: c["score"])
    a, b = best["a"], best["b"]
    # column centroid over a wider band, rows of the run
    w0, w1 = max(int(np.floor(jc)) - 4, 0), min(int(np.floor(jc)) + 6, 84)
    nz = np.where(exact[a:b + 1, w0:w1], NOISE_EXACT, NOISE_APPROX)
    nz = np.where(unst[a:b + 1, w0:w1], 1e3, nz)
    wb = np.maximum(np.abs(pic[a:b + 1, w0:w1] - bg[a:b + 1, w0:w1]) - nz, 0)
    col = float((wb.sum(0) * np.arange(w0, w1)).sum() / max(wb.sum(), 1e-6))
    # height prior: small Mario covers 6 rows. A shorter run in front of non-sky background (hill, bush) usually
    # lost its low-contrast part (legs / cap have about the hill's grey level): extend it to 6 rows on that side.
    ext = 0
    if b - a + 1 < 5 and visible_fraction(sx) >= 1:
        cj = slice(max(int(round(col)) - 1, 0), min(int(round(col)) + 2, 84))
        nr = bg.shape[0]
        below = bg[b + 1:min(a + 6, nr), cj]
        above = bg[max(b - 5, 0):a, cj]
        if below.size and (np.abs(below - SKY_V) > 8).mean() >= 0.5:
            b, ext = max(b, min(a + 5, GROUND_ROW - R0)), 1    # never below the ground surface row
        elif above.size and (np.abs(above - SKY_V) > 8).mean() >= 0.5:
            a, ext = max(b - 5, 0), -1
    need = MIN_MASS * max(visible_fraction(sx), 0.35)
    ok = best["mass"] >= need and best["score"] > 0
    out.update(found=bool(ok), top=int(a + R0), bottom=int(b + R0), col=col, mass=best["mass"],
               dark=best["dark"], extreme=best["extreme"], extended=ext)
    return out
