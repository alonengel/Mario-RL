"""Mario locator for the pit approaches (level x ~880-1460: pit 1 at 1104-1135, pit 2 at 1376-1423), calls 000 and 001.

Copied/adapted from work/analysis/jump-phase/locate.py (evidence, window_scores, viterbi) and pano.py (registration),
using the call-0 panorama of the static level (jump-phase/pano_med.npy, pano_iqr.npy) as background.
For each episode that reaches x >= 1000: contiguous rows from the first row with x >= 880 to the episode end or the first
row with x > 1460. Absolute scroll S per picture is found by registration against the panorama (wide search for the first
row, then prev-1 .. prev+18). Mario's screen x m = x_before - S; his feet row y comes from background subtraction in his
column band + per-episode Viterbi (rows 17..86; >= 84 means below the picture, i.e. in a pit).
Run from the packet folder:  python work/analysis/pit1/locpit.py
Saves work/analysis/pit1/loc_pit.npz with arrays per call: c{call}_rows, _S, _m, _y, _top, _conf, _regcost, _second.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from common import load_trace  # noqa: E402

PX = 256 / 84.0
K = 84 / 256.0
XMAX = 2400
R0 = 12
H = 6
YMIN, YMAX = 17, 86
LAM, DYMAX, TEL = 6.0, 10, 300.0
X_LO, X_HI = 880, 1460

MED = np.load(HERE.parent / "jump-phase" / "pano_med.npy")
IQR = np.load(HERE.parent / "jump-phase" / "pano_iqr.npy")


def shifted(pic_prev, cols, d):
    u = cols + d * K
    c0 = np.clip(np.floor(u).astype(int), 0, 83)
    c1 = np.clip(c0 + 1, 0, 83)
    f = (u - np.floor(u)).astype(np.float32)
    pp = pic_prev.astype(np.float32)
    out = pp[:, c0] * (1 - f) + pp[:, c1] * f
    valid = (u >= 0) & (u <= 83)
    return out, valid


def evidence(pic, S, m, prevs=()):
    lo = int(np.floor((m - 3) / PX))
    hi = int(np.ceil((m + 19) / PX))
    lo, hi = max(lo, 0), min(hi, 83)
    c = np.arange(lo, hi + 1)
    X = np.clip(np.rint(S + (c + 0.5) * PX - 0.5).astype(int), 0, XMAX - 1)
    bg = MED[:, X]
    nz = IQR[:, X]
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


def reg_costs(pic, x, cand):
    c = np.arange(84)
    keep = (c >= 1) & (c <= 82)
    p = pic[R0:].astype(np.float32)
    costs = np.full(len(cand), np.inf)
    for j, Sc in enumerate(cand):
        X = np.rint(Sc + (c + 0.5) * PX - 0.5).astype(int)
        mi = x - Sc
        lo, hi = np.floor((mi - 6) / PX), np.ceil((mi + 22) / PX)
        good = keep & (X >= 0) & (X < XMAX) & ~((c >= lo) & (c <= hi))
        b = MED[R0:, np.clip(X, 0, XMAX - 1)]
        good = good & ~np.isnan(b).any(0)
        if good.sum() < 40:
            continue
        costs[j] = np.abs(p[:, good] - b[:, good]).mean()
    return costs


def region_rows(t, res):
    ep, x = t["episode"], t["x_before"]
    out = []
    for r in res["episodes"]:
        if r["max_x"] < 1000:
            continue
        rows = np.flatnonzero(ep == r["episode"])
        xs = x[rows]
        start = np.flatnonzero(xs >= X_LO)[0]
        after = np.flatnonzero(xs[start:] > X_HI)
        stop = start + after[0] if len(after) else len(rows)
        out.append(rows[start:stop])
    return out


def main():
    store = {}
    for call in (0, 1):
        t, res = load_trace(call)
        pics, x, ep = t["picture"], t["x_before"].astype(int), t["episode"]
        allr, allS, allm, ally, alltop, allconf, allcost, allsec = [], [], [], [], [], [], [], []
        for rr in region_rows(t, res):
            S = np.zeros(len(rr), int)
            cost = np.zeros(len(rr))
            sec = np.zeros(len(rr))
            for k, i in enumerate(rr):
                if k == 0:
                    cand = np.arange(max(0, x[i] - 160), x[i] + 1)
                else:
                    cand = np.arange(max(0, S[k - 1] - 1), S[k - 1] + 19)
                cs = reg_costs(pics[i], x[i], cand)
                o = np.argsort(cs)
                S[k] = cand[o[0]]
                cost[k] = cs[o[0]]
                # second best at least 3 px away
                far = [j for j in o[1:] if abs(cand[j] - cand[o[0]]) >= 3]
                sec[k] = cs[far[0]] if far else np.inf
            m = x[rr] - S
            Wall = np.zeros((len(rr), YMAX - YMIN + 1))
            for k, i in enumerate(rr):
                prevs = [(pics[rr[k - j]], S[k] - S[k - j]) for j in (1, 2) if k - j >= 0]
                E = evidence(pics[i], S[k], m[k], prevs)
                Wall[k], _ = window_scores(E)
                if k == 0:
                    pass
            ys = np.arange(YMIN, YMAX + 1)
            ydp = ys[viterbi(Wall)]
            conf = Wall[np.arange(len(rr)), ydp - YMIN] / 25.0
            # refine bottom/top rows
            y = np.zeros(len(rr))
            top = np.zeros(len(rr))
            for k, i in enumerate(rr):
                prevs = [(pics[rr[k - j]], S[k] - S[k - j]) for j in (1, 2) if k - j >= 0]
                E = evidence(pics[i], S[k], m[k], prevs)
                b = ydp[k]
                r0, r1 = max(R0, b - H + 1 - 2), min(83, b + 2)
                seg = E[r0:r1 + 1]
                sig = np.flatnonzero(seg > max(3.0, 0.2 * seg.max())) + r0 if seg.max() > 0 else np.array([], int)
                if len(sig) and b <= 83:
                    y[k] = sig.max()
                    top[k] = sig.min()
                else:
                    y[k] = b
                    top[k] = b - H + 1
            allr.append(rr); allS.append(S); allm.append(m); ally.append(y); alltop.append(top)
            allconf.append(conf); allcost.append(cost); allsec.append(sec)
            e = ep[rr[0]]
            print(f"call {call} ep {e:2d} rows {len(rr)} x {x[rr[0]]}..{x[rr[-1]]}  S {S[0]}..{S[-1]}  m med {np.median(m):.0f} "
                  f"min {m.min()} max {m.max()}  regcost med {np.median(cost):.2f} max {cost.max():.2f} "
                  f"min gap2 {np.min(sec - cost):.2f}  S non-monotone {int((np.diff(S) < 0).sum())}")
        for name, arr in (("rows", allr), ("S", allS), ("m", allm), ("y", ally), ("top", alltop), ("conf", allconf),
                          ("regcost", allcost), ("second", allsec)):
            store[f"c{call}_{name}"] = np.concatenate(arr)
    np.savez(HERE / "loc_pit.npz", **store)
    # validation against jump-phase loc.npz for call 0
    jl = np.load(HERE.parent / "jump-phase" / "loc.npz")
    jp = np.load(HERE.parent / "jump-phase" / "pano.npz")
    r0 = store["c0_rows"]
    dS = store["c0_S"] - jp["S"][r0]
    dy = store["c0_y"] - jl["y"][r0]
    print("call 0 validation: S equal", int((dS == 0).sum()), "/", len(r0), " |dS|<=1", int((np.abs(dS) <= 1).sum()),
          "; feet |dy|<=1:", int((np.abs(dy) <= 1).sum()), " |dy|>3:", int((np.abs(dy) > 3).sum()))


if __name__ == "__main__":
    main()
