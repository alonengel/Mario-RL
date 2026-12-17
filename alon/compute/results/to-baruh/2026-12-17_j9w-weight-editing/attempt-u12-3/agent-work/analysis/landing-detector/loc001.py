"""Mario locator + phase labels for call 001 (port of work/analysis/jump-phase/{pano,locate,labels}.py, which are
hard-coded to call 000; the code below is copied, not imported, so nothing is written outside this folder).
 1. absolute scroll S of every call-001 picture: registration against the call-000 level panorama (jump-phase/pano.npz)
    with the same candidate windows as pano.py (first picture 0..80 if its x > 80 else 0..8; then prev..prev+16)
 2. evidence / Viterbi / refinement exactly as locate.py, with the call-000 background median / IQR maps
 3. phase labels exactly as labels.py; support levels = call-000 support intervals + call-001 resting runs
Saves loc001.npz (y, top, conf, m, S, regcost) and labels001.npz (phase, land, valid, f)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import load_trace, stack_index  # noqa: E402

JP = ROOT / "work" / "analysis" / "jump-phase"
PX = 256 / 84.0
K = 84 / 256.0
XMAX = 2400
R0 = 12
H = 6
YMIN, YMAX = 17, 86
LAM, DYMAX, TEL = 6.0, 10, 300.0
CALL = 1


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
    return E, good, lo, hi


def window_scores(E):
    Ep = np.r_[E, np.zeros(YMAX - 83 + 1)]
    cs = np.r_[0, np.cumsum(Ep)]
    ys = np.arange(YMIN, YMAX + 1)
    return cs[ys + 1] - cs[ys + 1 - H], ys


def viterbi(Wall, lam=LAM, dymax=DYMAX, jump=TEL):
    T, Kk = Wall.shape
    D = np.arange(Kk)
    trans = -lam * np.abs(D[:, None] - D[None, :]).astype(np.float64)
    trans[np.abs(D[:, None] - D[None, :]) > dymax] = -jump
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


def register(t, pano):
    ep = t["episode"]
    pics = t["picture"]
    x = t["x_before"].astype(int)
    n = len(ep)
    S_reg = np.zeros(n, int)
    regcost = np.zeros(n, np.float32)
    c = np.arange(84)
    keep = (c >= 1) & (c <= 82)
    for e in np.unique(ep):
        rr = np.flatnonzero(ep == e)
        prev = None
        fx = x[rr[0]]
        for k, i in enumerate(rr):
            cand = (np.arange(0, 81) if fx > 80 else np.arange(0, 9)) if k == 0 else np.arange(max(0, prev), prev + 17)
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
            o = np.argmin(costs)
            S_reg[i] = cand[o]
            regcost[i] = costs[o]
            prev = S_reg[i]
    return S_reg, regcost


def support_map(f, ep, x):
    n = len(f)
    pts = {}
    k = 0
    while k < n:
        j = k
        while j + 1 < n and ep[j + 1] == ep[k] and np.abs(f[k:j + 2] - np.median(f[k:j + 2])).max() <= 1:
            j += 1
        if j - k + 1 >= 4:
            L = int(round(np.median(f[k:j + 1])))
            if L <= 66:
                pts.setdefault(L, []).extend(x[k:j].tolist())
        k = j + 1
    sup = []
    for L, xs in pts.items():
        xs = np.unique(xs)
        a = xs[0]
        for p, q in zip(xs[:-1], xs[1:]):
            if q - p > 12:
                sup.append((L, a - 2, p + 2))
                a = q
        sup.append((L, a - 2, xs[-1] + 2))
    return sup


SUP000 = [(49, 349, 379), (49, 726, 760), (50, 289, 371), (50, 721, 770), (50, 897, 921), (55, 597, 637),
          (56, 603, 647), (60, 450, 478)]


def labels(t, f, top, conf):
    ep = t["episode"]
    x = t["x_before"].astype(int)
    c = (f + top) / 2.0
    n = len(f)
    sup = SUP000 + support_map(f, ep, x)
    phase = np.full(n, 4, int)
    first = np.r_[True, ep[1:] != ep[:-1]]
    for k in range(n):
        if first[k]:
            continue
        levels = {72} | {L for L, lo, hi in sup if lo <= x[k] <= hi}
        d1 = c[k] - c[k - 1]
        k2 = k - 2 if k >= 2 and ep[k - 2] == ep[k] else k - 1
        d2 = c[k] - c[k2]
        if abs(f[k] - f[k - 1]) > 10 or (conf[k] < 1.5 and f[k] < 82):
            phase[k] = 4
            continue
        df, dt = f[k] - f[k - 1], top[k] - top[k - 1]
        g = any((L - 1 <= f[k] <= L + 1 and df >= -1) or
                (L - 3 <= f[k] <= L + 1 and abs(df) <= 2 and abs(dt) <= 1) or
                (L - 3 <= f[k] <= L - 2 and L - 7 <= top[k] <= L - 4 and df >= 0 and dt >= 0) for L in levels)
        if g:
            phase[k] = 0
        elif f[k] >= 82:
            phase[k] = 2
        elif d1 <= -0.75 or (abs(d1) < 0.75 and d2 <= -1.0):
            phase[k] = 1
        elif d1 >= 0.75 or (abs(d1) < 0.75 and d2 >= 1.0):
            phase[k] = 2
        else:
            phase[k] = 0 if any(L - 3 <= f[k] <= L + 1 for L in levels) else 3
    nxt_same = np.r_[ep[1:] == ep[:-1], False]
    land = np.zeros(n, bool)
    land[:-1] = (phase[:-1] == 2) & (phase[1:] == 0) & nxt_same[:-1]
    return phase, land, sup


def main():
    t, _ = load_trace(CALL)
    ep = t["episode"]
    pics = t["picture"]
    x = t["x_before"].astype(int)
    n = len(ep)
    pano = np.load(JP / "pano.npz")["pano"]
    med = np.load(JP / "pano_med.npy")
    iqr = np.load(JP / "pano_iqr.npy")
    S, regcost = register(t, pano)
    m = x - S
    print("registered; regcost percentiles", np.percentile(regcost, [50, 90, 99, 100]).round(2), " m pct",
          np.percentile(m, [0, 5, 50, 95, 100]))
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
    for e_ in np.unique(ep):
        rr = np.flatnonzero(ep == e_)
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
            y[i] = sig.max()
            top[i] = sig.min()
        else:
            y[i] = b
            top[i] = b - H + 1
    np.savez(HERE / "loc001.npz", y=y, y_dp=y_dp, top=top, conf=conf, m=m, S=S, regcost=regcost)
    f = y.astype(int)
    phase, land, sup = labels(t, f, top.astype(float), conf)
    _, valid, _ = stack_index(t)
    np.savez(HERE / "labels001.npz", phase=phase, land=land, valid=valid, f=f)
    print("support intervals used:", sorted(sup))
    cnt = np.bincount(phase[valid], minlength=5)
    print("rebuilt rows", int(valid.sum()), "phase counts G/U/D/APEX/UNSURE:", cnt.tolist(), " LAND:", int(land[valid].sum()))
    HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
    act = t["action"]
    prv = np.r_[False, ep[1:] == ep[:-1]]
    nxt = np.r_[ep[1:] == ep[:-1], False]
    kk = np.flatnonzero(prv & nxt)
    G, U = phase == 0, phase == 1
    press = np.zeros(n, bool)
    press[kk] = HAS_A[act[kk]] & ~HAS_A[act[kk - 1]]
    gk = kk[G[kk]]
    print("physics check: GROUND rows with an A press:", int(press[gk].sum()), " -> UP next:",
          int((press[gk] & U[gk + 1]).sum()), "; GROUND->UP transitions:", int(U[gk + 1].sum()),
          " of which with a press:", int((U[gk + 1] & press[gk]).sum()))
    held = gk[HAS_A[act[gk]] & HAS_A[act[gk - 1]]]
    print("GROUND rows with A held through:", len(held), " -> UP next:", int(U[held + 1].sum()))


if __name__ == "__main__":
    main()
