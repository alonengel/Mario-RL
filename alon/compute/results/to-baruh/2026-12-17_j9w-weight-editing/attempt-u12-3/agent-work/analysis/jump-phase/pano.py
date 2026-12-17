"""Level panorama (static background of 1-1 in level coordinates) + absolute scroll per picture.

1. Cumulative scroll C from the pairwise increments (scroll.npz).
2. Panorama v0 from episodes whose first x <= 80 (absolute scroll S = C, i.e. no scroll during the random start):
   every picture column c (1..82) is a sample of the antialiased level at level x = S + (c+0.5)*256/84 - 0.5
   (rounded to 1 px); columns within Mario's band (from x_before) are excluded; per-pixel median over all samples.
3. Every picture is registered against the panorama: search S in a window, cost = mean |pic - pano(S)| over rows 12-83
   outside Mario's band. For episodes with first x > 80 the first picture is searched over 0..80.
4. Panorama v1 from all episodes with registered scroll.
Saves pano.npz: pano (84, XMAX) float32 (nan where unseen), S (n,), S_cum (n,), regcost (n,), m (n,) screen x of Mario.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
PX = 256 / 84.0
XMAX = 2400
R0 = 12  # first row used (below HUD)


def col_level_x(S):
    """(n,84) integer level x of each picture column centre."""
    c = np.arange(84)
    return np.rint(S[:, None] + (c + 0.5) * PX - 0.5).astype(int)


def band_mask(m):
    """(n,84) True for columns that may contain Mario (screen x m..m+16, with margin)."""
    c = np.arange(84)
    lo = np.floor((m[:, None] - 6) / PX)
    hi = np.ceil((m[:, None] + 22) / PX)
    return (c[None] >= lo) & (c[None] <= hi)


def build_pano(pics, S, m, use):
    idx = np.flatnonzero(use)
    X = col_level_x(S[idx])  # (k,84)
    ok = (~band_mask(m[idx])) & (np.arange(84)[None] >= 1) & (np.arange(84)[None] <= 82) & (X >= 0) & (X < XMAX)
    pano = np.full((84, XMAX), np.nan, np.float32)
    cnt = np.zeros((84, XMAX), np.int32)
    Xf = X[ok]
    for r in range(R0, 84):
        v = pics[idx, r, :][ok].astype(np.int64)
        h = np.bincount(Xf * 256 + v, minlength=XMAX * 256).reshape(XMAX, 256)
        n = h.sum(1)
        cs = np.cumsum(h, axis=1)
        med = (cs < (n[:, None] + 1) / 2).sum(1)  # lower median
        pano[r] = np.where(n > 0, med, np.nan)
        cnt[r] = n
    return pano, cnt


def reg_cost(pics, i, S_cand, m_i, pano):
    """cost of picture i for each candidate absolute scroll."""
    p = pics[i, R0:].astype(np.float32)
    out = np.full(len(S_cand), np.inf)
    c = np.arange(84)
    keep = (c >= 1) & (c <= 82)
    for k, S in enumerate(S_cand):
        mm = (x_i - S) if (m_i is None) else m_i
        X = np.rint(S + (c + 0.5) * PX - 0.5).astype(int)
        good = keep & (X >= 0) & (X < XMAX)
        b = pano[R0:, np.clip(X, 0, XMAX - 1)]
        good = good & ~np.isnan(b).any(0)
        if good.sum() < 40:
            continue
        out[k] = np.nanmean(np.abs(p[:, good] - b[:, good]))
    return out


def main():
    t, res = load_trace(0)
    ep = t["episode"]
    pics = t["picture"]
    x = t["x_before"].astype(int)
    n = len(ep)
    z = np.load(OUT / "scroll.npz")
    inc = z["inc"].copy()
    inc[inc < 0] = 0
    C = np.zeros(n, int)
    first_x = {}
    for e in range(30):
        rr = np.flatnonzero(ep == e)
        C[rr] = np.cumsum(inc[rr])
        first_x[e] = x[rr[0]]
    S = C.copy()
    m = x - S
    use0 = np.array([first_x[e] <= 80 for e in ep])
    pano, cnt = build_pano(pics, S, m, use0)
    print("pano v0 built; columns seen:", int((cnt[40] > 0).sum()))
    # register every picture
    S_reg = np.zeros(n, int)
    regcost = np.zeros(n, np.float32)
    second = np.zeros(n, np.float32)
    c = np.arange(84)
    keep = (c >= 1) & (c <= 82)
    for e in range(30):
        rr = np.flatnonzero(ep == e)
        prev = None
        for k, i in enumerate(rr):
            if k == 0:
                cand = np.arange(0, 81) if first_x[e] > 80 else np.arange(0, 9)
            else:
                cand = np.arange(max(0, prev), prev + 17)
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
            S_reg[i] = cand[o[0]]
            regcost[i] = costs[o[0]]
            second[i] = costs[o[1]] if len(o) > 1 else np.inf
            prev = S_reg[i]
    # compare with cumulative
    for e in range(30):
        rr = np.flatnonzero(ep == e)
        d = S_reg[rr] - C[rr]
        u, cc = np.unique(d, return_counts=True)
        print(f"ep {e:2d} first x {first_x[e]:4d}  S_reg - S_cum values (value:count): "
              + " ".join(f"{a}:{b}" for a, b in list(zip(u.tolist(), cc.tolist()))[:12])
              + f"   regcost med {np.median(regcost[rr]):.2f} max {regcost[rr].max():.2f}")
    m_reg = x - S_reg
    pano1, cnt1 = build_pano(pics, S_reg, m_reg, np.ones(n, bool))
    np.savez(OUT / "pano.npz", pano=pano1, cnt=cnt1, pano0=pano, S=S_reg, S_cum=C, regcost=regcost, second=second,
             m=m_reg)
    print("min m", m_reg.min(), "max m", m_reg.max())
    print("regcost percentiles", np.percentile(regcost, [50, 90, 99, 99.9]).round(2),
          " gap to second best p1/p5/p50:", np.percentile(second - regcost, [1, 5, 50]).round(2))


if __name__ == "__main__":
    main()
