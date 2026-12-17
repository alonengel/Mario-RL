"""Mario locator + Goomba finder for call 001 (and call 000 for validation), adapted copies of
work/analysis/jump-phase/{pano.py,locate.py} and work/analysis/pipe-zone/goombas.py (read-only inputs: the call-000
level panorama jump-phase/pano.npz, pano_med.npy, pano_iqr.npy).
 1. absolute scroll S per picture: registration against the call-000 panorama (as in pano.py).
 2. feet row y / top row of Mario: background subtraction in Mario's band + Viterbi per episode (as in locate.py).
 3. Goombas: black feet on picture row 72 with a dark body above (as in pipe-zone/goombas.py); level x = S-based.
python work/analysis/pipe3-zone-v2/s1_locate.py CALL   -> loc_CALL.npz in this folder
"""
import sys

import numpy as np

from p3c import HERE, ROOT, PX, load_trace

JP = ROOT / "work" / "analysis" / "jump-phase"
XMAX = 2400
R0 = 12
H = 6
YMIN, YMAX = 17, 86
LAM, DYMAX, TEL = 6.0, 10, 300.0
K = 84 / 256.0


def register(pics, x, ep, pano):
    n = len(ep)
    S = np.zeros(n, int)
    cost = np.zeros(n, np.float32)
    c = np.arange(84)
    keep = (c >= 1) & (c <= 82)
    for e in np.unique(ep):
        rr = np.flatnonzero(ep == e)
        prev = None
        for k, i in enumerate(rr):
            cand = np.arange(0, 121) if k == 0 else np.arange(max(0, prev), prev + 17)
            p = pics[i, R0:].astype(np.float32)
            costs = np.full(len(cand), np.inf)
            for j, Sc in enumerate(cand):
                X = np.rint(Sc + (c + 0.5) * PX - 0.5).astype(int)
                mi = x[i] - Sc
                lo, hi = np.floor((mi - 6) / PX), np.ceil((mi + 22) / PX)
                good = keep & (X >= 0) & (X < XMAX) & ~((c >= lo) & (c <= hi))
                b = pano[R0:, np.clip(X, 0, XMAX - 1)]
                good = good & ~np.isnan(b).any(0)
                if good.sum() < 40:
                    continue
                costs[j] = np.abs(p[:, good] - b[:, good]).mean()
            o = np.argsort(costs)
            S[i] = cand[o[0]]
            cost[i] = costs[o[0]]
            prev = S[i]
    return S, cost


def shifted(pic_prev, cols, d):
    u = cols + d * K
    c0 = np.clip(np.floor(u).astype(int), 0, 83)
    c1 = np.clip(c0 + 1, 0, 83)
    f = (u - np.floor(u)).astype(np.float32)
    pp = pic_prev.astype(np.float32)
    out = pp[:, c0] * (1 - f) + pp[:, c1] * f
    valid = (u >= 0) & (u <= 83)
    return out, valid


def evidence(pic, S, m, med, iqr, prevs=()):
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
    return E


def window_scores(E):
    Ep = np.r_[E, np.zeros(YMAX - 83 + 1)]
    cs = np.r_[0, np.cumsum(Ep)]
    ys = np.arange(YMIN, YMAX + 1)
    return cs[ys + 1] - cs[ys + 1 - H]


def viterbi(Wall):
    T, Kk = Wall.shape
    D = np.arange(Kk)
    trans = -LAM * np.abs(D[:, None] - D[None, :]).astype(np.float64)
    trans[np.abs(D[:, None] - D[None, :]) > DYMAX] = -TEL
    score = Wall[0].astype(np.float64)
    back = np.zeros((T, Kk), int)
    for t in range(1, T):
        tot = score[:, None] + trans
        back[t] = tot.argmax(0)
        score = tot.max(0) + Wall[t]
    path = np.zeros(T, int)
    path[-1] = score.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def goombas(pic):
    """pipe-zone/goombas.py find(): centre columns of Goomba feet on row 72 with a dark body above."""
    p = pic.astype(int)
    cols = np.flatnonzero(p[72] < 75)
    groups = []
    for c in cols:
        if groups and c - groups[-1][-1] <= 2:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        a, b = max(0, g[0] - 3), min(84, g[-1] + 4)
        body = p[67:71, a:b]
        if (body < 108).sum() >= 2:
            out.append(float(np.mean(g)))
    return out


def main():
    call = int(sys.argv[1])
    t, _ = load_trace(call)
    ep, pics, x = t["episode"], t["picture"], t["x_before"].astype(int)
    n = len(ep)
    pano = np.load(JP / "pano.npz")["pano"]
    med = np.load(JP / "pano_med.npy")
    iqr = np.load(JP / "pano_iqr.npy")
    S, cost = register(pics, x, ep, pano)
    m = x - S
    ys = np.arange(YMIN, YMAX + 1)
    Wall = np.zeros((n, len(ys)), np.float32)
    E_all = np.zeros((n, 84), np.float32)
    for i in range(n):
        prevs = [(pics[i - k], S[i] - S[i - k]) for k in (1, 2) if i - k >= 0 and ep[i - k] == ep[i]]
        E = evidence(pics[i], S[i], m[i], med, iqr, prevs)
        E_all[i] = E
        Wall[i] = window_scores(E)
    y_dp = np.zeros(n, int)
    for e in np.unique(ep):
        rr = np.flatnonzero(ep == e)
        y_dp[rr] = ys[viterbi(Wall[rr])]
    y = np.zeros(n, np.float32)
    top = np.zeros(n, np.float32)
    conf = np.zeros(n, np.float32)
    for i in range(n):
        E = E_all[i]
        b = y_dp[i]
        conf[i] = Wall[i, b - YMIN] / 25.0
        r0, r1 = max(R0, b - H + 1 - 2), min(83, b + 2)
        seg = E[r0:r1 + 1]
        sig = np.flatnonzero(seg > max(3.0, 0.2 * seg.max())) + r0 if seg.max() > 0 else np.array([], int)
        if len(sig):
            y[i], top[i] = sig.max(), sig.min()
        else:
            y[i], top[i] = b, b - H + 1
    gx = np.full((n, 6), np.nan)
    for i in range(n):
        for k, c in enumerate(goombas(pics[i])[:6]):
            # feet-centre column -> level x of the Goomba's left edge (same calibration as pipe-zone: col*PX - 6)
            gx[i, k] = S[i] + c * PX - 6
    np.savez(HERE / f"loc_{call:03d}.npz", S=S, regcost=cost, m=m, y=y, y_dp=y_dp, top=top, conf=conf, gx=gx)
    print("saved", f"loc_{call:03d}.npz", "regcost p50/p99", np.percentile(cost, [50, 99]).round(2))


if __name__ == "__main__":
    main()
