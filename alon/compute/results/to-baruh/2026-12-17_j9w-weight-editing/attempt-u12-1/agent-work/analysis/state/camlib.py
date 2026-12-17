"""Camera (screen scroll) estimation and static-background panoramas for the recorded pictures.

Geometry: picture = 256x240 NES screen resized to 84x84 (bilinear, antialias).
Picture column j is centred on screen x (j + 0.5) * S - 0.5, S = 256 / 84; row r on screen y (r + 0.5) * SY - 0.5.
The level has no vertical scrolling in 1-1, so a picture is a horizontal window [cam, cam + 256) of the level.
Because 64 screen px = exactly 21 picture columns, two pictures whose cameras differ by a multiple of 64 sample
the level on the same grid (pixel-exact up to moving objects): used for the exact background ("phase panorama").
"""
import numpy as np

S = 256 / 84
SY = 240 / 84
R0 = 12          # first picture row below the HUD (HUD text is in rows 5..11)
SKY = 137
MAXS = 15        # largest scroll searched per decision (screen px); Mario's top speed gives <= ~12

J = np.arange(84, dtype=np.float64)
XJ = (J + 0.5) * S - 0.5            # screen x of the centre of picture column j


def _shift_tables():
    tabs = []
    for s in range(MAXS + 1):
        pos = J + s / S
        ok = (pos >= 0) & (pos <= 83)
        p = pos[ok]
        lo = np.floor(p).astype(int)
        hi = np.minimum(lo + 1, 83)
        f = (p - lo).astype(np.float32)
        tabs.append((ok, lo, hi, f))
    return tabs


TABS = _shift_tables()


def prev_index(ep, st):
    """index of the previous decision of the same episode (step - 1), else -1."""
    n = len(ep)
    prev = np.full(n, -1, dtype=np.int64)
    same = (ep[1:] == ep[:-1]) & (st[1:] == st[:-1] + 1)
    prev[1:][same] = np.arange(n - 1)[same]
    return prev


def scroll_errors(a, b):
    """errors (MAXS+1,) of b (newer picture) against a shifted by s screen px, rows R0.."""
    a = a[R0:].astype(np.float32)
    b = b[R0:].astype(np.float32)
    out = np.empty(MAXS + 1, dtype=np.float32)
    for s, (ok, lo, hi, f) in enumerate(TABS):
        ai = a[:, lo] * (1 - f) + a[:, hi] * f
        out[s] = np.abs(b[:, ok] - ai).mean()
    return out


def relative_scroll(pic, prev):
    """per row: scroll s (screen px) since the previous decision (0 if no previous), and confidence
    (second-best error minus best error among shifts at least 2 px away)."""
    n = len(pic)
    s = np.zeros(n, dtype=np.int64)
    conf = np.full(n, np.nan, dtype=np.float32)
    best = np.full(n, np.nan, dtype=np.float32)
    for i in np.flatnonzero(prev >= 0):
        e = scroll_errors(pic[prev[i]], pic[i])
        k = int(np.argmin(e))
        s[i] = k
        far = np.abs(np.arange(MAXS + 1) - k) >= 2
        conf[i] = e[far].min() - e[k]
        best[i] = e[k]
    return s, conf, best


class Panorama:
    """Static level background accumulated from pictures with known cameras.

    generic: screen-px resolution (rows R0..83), samples splatted with linear weights (slightly smoothed).
    phase:   per camera phase (cam % 64) at picture resolution: exact where some picture with the same phase covers it.
    Pixels near Mario (a level-x window per row, see build) are never accumulated. Two passes: the second pass drops samples
    that differ by more than `tol` from the first-pass mean (moving enemies).
    """

    def __init__(self, length):
        self.L = length
        self.nr = 84 - R0

    def build(self, pic, cam, xm, rows, tol=24.0):
        """xm: Mario's level x per row (1-D), or a pair (lo, hi) of arrays: level-x window never accumulated."""
        if isinstance(xm, tuple):
            xlo, xhi = xm
        else:
            xlo, xhi = xm - 6, xm + 22
        nr, L = self.nr, self.L
        K = (L // 64 + 2) * 21 + 84
        self.K = K
        ref = None
        ref_ph = None
        for it in range(2):
            gs = np.zeros((nr, L + 2), np.float64)
            gw = np.zeros((nr, L + 2), np.float64)
            gb = np.zeros((nr, L + 2), np.float64)     # weight of outlier samples (pass 2)
            ps = np.zeros((64, nr, K), np.float64)
            pw = np.zeros((64, nr, K), np.float64)
            pb = np.zeros((64, nr, K), np.float64)
            for i in rows:
                c = int(cam[i])
                v = pic[i, R0:].astype(np.float64)
                X = c + XJ
                keep = (X < xlo[i]) | (X > xhi[i])
                if it == 1:
                    bg = self._interp(ref, c)
                    phb = ref_ph[c % 64][:, (c // 64) * 21:(c // 64) * 21 + 84]
                    use = np.where(np.isnan(phb), bg, phb)
                    good = (np.abs(v - use) <= tol) & keep[None, :]
                    bad = (np.abs(v - use) > tol) & keep[None, :]
                else:
                    good = np.broadcast_to(keep[None, :], v.shape)
                    bad = np.zeros(v.shape, bool)
                lo = np.floor(X).astype(int)
                f = X - lo
                for cols, fw in ((lo, 1 - f), (lo + 1, f)):
                    ok = (cols >= 0) & (cols < L + 2)
                    ww = fw[None, :] * good
                    np.add.at(gs, (slice(None), cols[ok]), (ww * v)[:, ok])
                    np.add.at(gw, (slice(None), cols[ok]), ww[:, ok])
                    if it == 1:
                        np.add.at(gb, (slice(None), cols[ok]), (fw[None, :] * bad)[:, ok])
                k0 = (c // 64) * 21
                ps[c % 64, :, k0:k0 + 84] += v * good
                pw[c % 64, :, k0:k0 + 84] += good
                pb[c % 64, :, k0:k0 + 84] += bad
            with np.errstate(invalid="ignore", divide="ignore"):
                ref = np.where(gw > 0.05, gs / np.maximum(gw, 1e-9), np.nan)
                ref_ph = np.where(pw > 0, ps / np.maximum(pw, 1e-9), np.nan)
            ref = _fill_nan_rows(ref)
        self.g = ref
        self.ph = ref_ph
        self.phw = pw
        # unstable pixels: a large share of the (non-Mario) samples disagree with the mean, e.g. flashing '?' blocks
        with np.errstate(invalid="ignore", divide="ignore"):
            self.g_unst = (gb / np.maximum(gb + gw, 1e-9) > 0.25) & (gb + gw >= 3)
            self.ph_unst = (pb / np.maximum(pb + pw, 1e-9) > 0.25) & (pb + pw >= 3)
        return self

    def _interp(self, g, c):
        X = c + XJ
        lo = np.clip(np.floor(X).astype(int), 0, self.L)
        f = X - np.floor(X)
        return g[:, lo] * (1 - f)[None, :] + g[:, lo + 1] * f[None, :]

    def background(self, c):
        """(rows R0..83, 84) background for camera c: exact phase panorama where known, else generic;
        plus the exactness mask and the unstable mask (flashing blocks etc.)."""
        c = int(c)
        bg = self._interp(self.g, c)
        k0 = (c // 64) * 21
        phb = self.ph[c % 64][:, k0:k0 + 84]
        exact = ~np.isnan(phb)
        X = c + XJ
        lo = np.clip(np.floor(X).astype(int), 0, self.L)
        gun = self.g_unst[:, lo] | self.g_unst[:, lo + 1]
        unst = self.ph_unst[c % 64][:, k0:k0 + 84] | gun
        return np.where(exact, phb, bg), exact, unst

    def match_error(self, p, c):
        bg = self._interp(self.g, c)
        d = np.abs(p[R0:].astype(np.float64) - bg)
        return np.nanmean(d)


def _fill_nan_rows(g):
    """fill NaN columns by nearest valid column (per row)."""
    out = g.copy()
    for r in range(g.shape[0]):
        v = out[r]
        bad = np.isnan(v)
        if bad.all():
            out[r] = SKY
            continue
        if bad.any():
            idx = np.flatnonzero(~bad)
            near = idx[np.clip(np.searchsorted(idx, np.flatnonzero(bad)), 0, len(idx) - 1)]
            v[bad] = v[near]
    return out
