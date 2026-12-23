"""Scroll estimate per trace row (statistics only, used to label recorded pictures).

Coarse: scroll = x_before + 7 - 3.048 * (col + 0.5)   (col = column of Mario's face in the 84-wide picture).
Fine:   the ground bricks repeat every 16 screen px = 5.25 picture px; the phase of that pattern in the bottom rows
        gives the scroll modulo 16 px to a fraction of a pixel.  The scroll never decreases and moves less than
        16 px per decision, so the phase is unwrapped along every game, anchored to the coarse value at the start.
"""
import numpy as np

OMEGA = 2 * np.pi * (256.0 / 84.0) / 16.0     # radians per picture column
ROWS = slice(74, 83)


def phase(pictures):
    """(N, 84, 84) -> phase in px of scroll (0 .. 16), up to a constant."""
    cols = np.arange(84)
    z = (pictures[:, ROWS, :].astype(np.float64).sum(1) * np.exp(-1j * OMEGA * cols)[None, :]).sum(1)
    return (np.angle(z) % (2 * np.pi)) * 16.0 / (2 * np.pi)


def coarse_scroll(trace, track):
    ep, x = trace["episode"], trace["x_before"].astype(float)
    col = track["col"].astype(float)
    s = np.full(len(x), np.nan)
    for e in np.unique(ep):
        idx = np.flatnonzero(ep == e)
        c = col[idx].copy()
        good = np.flatnonzero(c >= 0)
        if good.size == 0:
            continue
        for k in range(len(c)):
            if c[k] < 0:
                c[k] = c[good[np.argmin(np.abs(good - k))]]
        s[idx] = np.maximum(x[idx] + 7 - 3.048 * (c + 0.5), 0.0)
    return s


def scroll_of(trace, track, phase0=None, sign=None, return_cal=False):
    """Fine scroll per row.  phase0/sign: calibration (phase at scroll 0, direction); found from the data if None."""
    ep = trace["episode"]
    ph = phase(trace["picture"])
    cs = coarse_scroll(trace, track)
    if sign is None:
        # direction: when the coarse scroll advances by d (0 < d < 8), the phase advances by +d or -d
        same = np.r_[False, ep[1:] == ep[:-1]]
        d = np.r_[0, np.diff(cs)]
        dp = np.r_[0, np.diff(ph)]
        m = same & (d > 9) & (d < 14)
        up = np.mean(np.abs(((dp[m] - d[m]) + 8) % 16 - 8))
        dn = np.mean(np.abs(((-dp[m] - d[m]) + 8) % 16 - 8))
        sign = 1.0 if up < dn else -1.0
    if phase0 is None:
        m0 = cs <= 0.5
        z = np.exp(1j * 2 * np.pi * ph[m0] / 16.0).mean()
        phase0 = (np.angle(z) % (2 * np.pi)) * 16.0 / (2 * np.pi)
    fine = (sign * (ph - phase0)) % 16.0              # scroll modulo 16
    s = np.zeros(len(ph))
    col = track["col"]
    for e in np.unique(ep):
        idx = np.flatnonzero(ep == e)
        # anchor: the first decision where Mario was tracked; the value congruent to the phase nearest to coarse
        tracked = [k for k in range(len(idx)) if col[idx[k]] >= 0]
        a = tracked[0] if tracked else 0
        ia = idx[a]
        s[ia] = max(cs[ia] - (((cs[ia] - fine[ia]) + 8.0) % 16.0 - 8.0), 0.0)
        prev = s[ia]
        for i in idx[a + 1:]:                         # forward: the scroll grows by -2 .. 14 px per decision
            d = (fine[i] - prev) % 16.0
            if d > 14.0:
                d -= 16.0
            prev = prev + d
            s[i] = prev
        prev = s[ia]
        for i in idx[:a][::-1]:                       # backward
            d = (prev - fine[i]) % 16.0
            if d > 14.0:
                d -= 16.0
            prev = max(prev - d, 0.0)
            s[i] = prev
    if return_cal:
        return s, phase0, sign
    return s
