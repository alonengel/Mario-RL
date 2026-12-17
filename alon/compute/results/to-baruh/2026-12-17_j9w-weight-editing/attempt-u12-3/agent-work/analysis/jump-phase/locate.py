"""Mario locator for the recorded 84x84 pictures (call 000). Run from the packet folder:
    <python> work/analysis/jump-phase/locate.py

Method (no learned model, only image registration + background subtraction + continuity):
 1. Horizontal scroll: scroll.npz (scroll.py: pairwise registration of consecutive pictures, integer screen px) and
    pano.npz (pano.py: a median panorama of the static level in level coordinates; every picture is registered to
    it -> absolute scroll S per picture; agrees with the cumulative pairwise scroll in all 13143 pictures up to one
    constant per episode). Mario's screen x m = x_before - S (screen px), so his COLUMN band is known from x_before.
 2. Background for each picture = panorama sampled at the picture's level columns. Noise map = inter-quartile range
    of the panorama samples per (row, level x) (large at flashing '?' blocks, Goomba paths, edges).
 3. Evidence e(r,c) = max(0, |pic - background| - 4 - 1.5*IQR) inside Mario's column band (screen x m-3 .. m+19),
    weighted by (a) colour compatibility: pixels outside [min(95,bg)-3, max(176,bg)+3] cannot be Mario (Goomba black,
    white score text) and count -2x; (b) motion: pixels equal (<=12) to the scroll-compensated picture 1 and 2
    decisions earlier are static in the level (squashed Goombas, used blocks) and get weight 0.3; (c) column overlap
    with Mario's sprite span. Row evidence E(r) = sum over band columns; window score W(y) = E(y-5..y) (small Mario
    is ~6 rows tall), y = row of Mario's FEET (bottom of the window).
 4. Per episode, a Viterbi path over y (rows 17..86; 84-86 = below the picture / falling into a pit) maximises
    sum W(y_t) - 6*|y_t - y_{t-1}| with |dy| <= 10 rows per decision, or a re-acquisition jump at cost 300.
 5. Refinement: the precise bottom/top rows of significant evidence inside the chosen window +-2 rows.
Versions: v1 (no colour/motion terms) locked onto Goombas under a jumping Mario and onto score popups; v2 (colour
term) still followed squashed Goombas on bright bushes; v3 (this file) fixes both (see REPORT.md, validation PNGs).
Saves loc.npz: y (feet row, refined), y_dp (window bottom), top, conf (W at the chosen y / 25), colc (evidence-
weighted column), m, S, band_lo, band_hi.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
PX = 256 / 84.0
K = 84 / 256.0
XMAX = 2400
R0 = 12
H = 6           # window height (rows) for small Mario
YMIN, YMAX = 17, 86
LAM, DYMAX, TEL = 6.0, 10, 300.0


def pano_stats(pics, S, m):
    """Median and IQR per (row, level x) excluding Mario's band (same sampling as pano.py)."""
    n = len(S)
    c = np.arange(84)
    X = np.rint(S[:, None] + (c + 0.5) * PX - 0.5).astype(int)
    lo = np.floor((m[:, None] - 6) / PX)
    hi = np.ceil((m[:, None] + 22) / PX)
    ok = ~((c[None] >= lo) & (c[None] <= hi)) & (c[None] >= 1) & (c[None] <= 82) & (X >= 0) & (X < XMAX)
    med = np.full((84, XMAX), np.nan, np.float32)
    iqr = np.full((84, XMAX), np.nan, np.float32)
    Xf = X[ok]
    for r in range(R0, 84):
        v = pics[:, r, :][ok].astype(np.int64)
        h = np.bincount(Xf * 256 + v, minlength=XMAX * 256).reshape(XMAX, 256)
        cnt = h.sum(1)
        cs = np.cumsum(h, axis=1)
        q = lambda f: (cs < f * cnt[:, None]).sum(1)  # noqa: E731
        med[r] = np.where(cnt > 0, q(0.5), np.nan)
        iqr[r] = np.where(cnt > 0, q(0.75) - q(0.25), np.nan)
    return med, iqr


def shifted(pic_prev, cols, d):
    """Previous picture sampled at the level position of the current columns (scroll moved d px since then)."""
    u = cols + d * K
    c0 = np.clip(np.floor(u).astype(int), 0, 83)
    c1 = np.clip(c0 + 1, 0, 83)
    f = (u - np.floor(u)).astype(np.float32)
    pp = pic_prev.astype(np.float32)
    out = pp[:, c0] * (1 - f) + pp[:, c1] * f
    valid = (u >= 0) & (u <= 83)
    return out, valid


def evidence(pic, S, m, med, iqr, prevs=()):
    """Row evidence E (84,), per-pixel compatible evidence (84, ncols) in Mario's band, band column range.
    - background evidence e = max(0, |pic - panorama| - 4 - 1.5*IQR)
    - colour compatibility: value between min(95, bg) - 3 and max(176, bg) + 3 (Mario's pixels over sky are 95..175
      in 99.6% of cases; Goomba black and white score text fall outside); incompatible evidence counts -2x
    - motion weight: 1 if the pixel differs (>12) from the scroll-compensated picture 1 or 2 decisions earlier, else
      0.3 (static-in-level objects such as squashed Goombas, used blocks)
    - column weight: overlap of the column with Mario's sprite span (screen x m-2 .. m+18)."""
    lo = int(np.floor((m - 3) / PX))
    hi = int(np.ceil((m + 19) / PX))
    lo, hi = max(lo, 0), min(hi, 83)
    c = np.arange(lo, hi + 1)
    X = np.clip(np.rint(S + (c + 0.5) * PX - 0.5).astype(int), 0, XMAX - 1)
    bg = med[:, X]
    nz = iqr[:, X]
    bg = np.where(np.isnan(bg), 137.0, bg)
    nz = np.where(np.isnan(nz), 20.0, nz)
    p = pic[:, c].astype(np.float32)
    d = np.abs(p - bg)
    e = np.maximum(0.0, d - 4.0 - 1.5 * nz)
    e[:R0] = 0
    compat = (p >= np.minimum(95.0, bg) - 3) & (p <= np.maximum(176.0, bg) + 3)
    if prevs:
        moving = np.zeros_like(compat)
        for pic_prev, dS in prevs:
            sp, valid = shifted(pic_prev, c, dS)
            moving |= (np.abs(p - sp) > 12) | ~valid[None, :]
        wm = np.where(moving, 1.0, 0.3)
    else:
        wm = np.ones_like(e)
    a0 = np.maximum(c * PX, m - 2)
    a1 = np.minimum((c + 1) * PX, m + 18)
    wc = np.clip((a1 - a0) / PX, 0, 1)[None, :]
    good = e * compat * wm * wc
    E = good.sum(1) - 2.0 * (e * ~compat * wc).sum(1)
    return E, good, lo, hi


def window_scores(E):
    """W[y] for feet row y in YMIN..YMAX: sum of E over rows y-H+1..y (rows >= 84 count as 0)."""
    Ep = np.r_[E, np.zeros(YMAX - 83 + 1)]
    cs = np.r_[0, np.cumsum(Ep)]
    ys = np.arange(YMIN, YMAX + 1)
    return cs[ys + 1] - cs[ys + 1 - H], ys


def viterbi(Wall, lam=LAM, dymax=DYMAX, jump=TEL):
    T, K = Wall.shape
    D = np.arange(K)
    trans = -lam * np.abs(D[:, None] - D[None, :]).astype(np.float64)
    trans[np.abs(D[:, None] - D[None, :]) > dymax] = -jump  # re-acquisition after a loss
    score = Wall[0].astype(np.float64)
    back = np.zeros((T, K), int)
    for t in range(1, T):
        tot = score[:, None] + trans  # prev x cur
        back[t] = tot.argmax(0)
        score = tot.max(0) + Wall[t]
    path = np.zeros(T, int)
    path[-1] = score.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def main():
    t, _ = load_trace(0)
    ep = t["episode"]
    pics = t["picture"]
    x = t["x_before"].astype(int)
    z = np.load(OUT / "pano.npz")
    S, m = z["S"], z["m"]
    n = len(ep)
    med, iqr = pano_stats(pics, S, m)
    ys = np.arange(YMIN, YMAX + 1)
    Wall = np.zeros((n, len(ys)), np.float32)
    E_all = np.zeros((n, 84), np.float32)
    band = np.zeros((n, 2), int)
    e_store = {}
    for i in range(n):
        prevs = [(pics[i - k], S[i] - S[i - k]) for k in (1, 2) if i - k >= 0 and ep[i - k] == ep[i]]
        E, e, lo, hi = evidence(pics[i], S[i], m[i], med, iqr, prevs)
        E_all[i] = E
        band[i] = lo, hi
        Wall[i], _ = window_scores(E)
        e_store[i] = e
    y_dp = np.zeros(n, int)
    for e_ in range(30):
        rr = np.flatnonzero(ep == e_)
        y_dp[rr] = ys[viterbi(Wall[rr])]
    # refinement: significant rows within the window +-2
    y = np.zeros(n, np.float32)
    top = np.zeros(n, np.float32)
    conf = np.zeros(n, np.float32)
    colc = np.full(n, np.nan, np.float32)
    for i in range(n):
        E = E_all[i]
        b = y_dp[i]
        conf[i] = Wall[i, b - YMIN] / 25.0
        r0, r1 = max(R0, b - H + 1 - 2), min(83, b + 2)
        seg = E[r0:r1 + 1]
        sig = np.flatnonzero(seg > max(3.0, 0.2 * seg.max())) + r0 if seg.max() > 0 else np.array([], int)
        if len(sig):
            y[i] = sig.max()
            top[i] = sig.min()
            e = e_store[i][r0:r1 + 1]
            w = e.sum(0)
            if w.sum() > 0:
                colc[i] = band[i, 0] + (w * np.arange(len(w))).sum() / w.sum()
        else:
            y[i] = b
            top[i] = b - H + 1
    np.savez(OUT / "loc.npz", y=y, y_dp=y_dp, top=top, conf=conf, colc=colc, m=m, S=S, band_lo=band[:, 0],
             band_hi=band[:, 1], E=E_all, iqr_med=np.nanmedian(iqr[R0:], axis=None))
    np.save(OUT / "pano_iqr.npy", iqr)
    np.save(OUT / "pano_med.npy", med)
    print("feet row histogram (y_dp):", {int(k): int(v) for k, v in zip(*np.unique(y_dp, return_counts=True))})
    print("conf percentiles", np.percentile(conf, [1, 5, 10, 25, 50]).round(1))
    print("height (y - top + 1) histogram:", {int(k): int(v) for k, v in zip(*np.unique(y - top + 1, return_counts=True))})


if __name__ == "__main__":
    main()
