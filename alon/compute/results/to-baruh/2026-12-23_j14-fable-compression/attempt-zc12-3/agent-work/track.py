"""Analysis helpers (not a game simulation): estimate the camera position of each recorded picture, build a
background panorama of the level from the recorded pictures, and locate the moving things (Mario, enemies)."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *
SC = 256 / 84.0          # screen pixels per picture pixel, horizontally

def scroll_speed(v):
    if v <= 1: return max(v, 0.0)
    if v < 2: return 1.0
    return v - 1.0

def camera(xs, S0=None):
    """xs: world x of Mario at each decision of one episode. Returns estimated screen-left world x per decision."""
    S = max(0.0, xs[0] - 96.0) if S0 is None else S0
    out = [S]
    for a, b in zip(xs[:-1], xs[1:]):
        v = (b - a) / 4.0
        x = float(a)
        for _ in range(4):
            x += v
            if v > 0:
                msx = x - S
                if msx >= 112: S += v
                elif msx >= 80: S += scroll_speed(v)
            if x - S < 0: pass
        out.append(S)
    return np.array(out)

def cameras(t):
    S = np.zeros(len(t["episode"]))
    for ep in np.unique(t["episode"]):
        m = np.flatnonzero(t["episode"] == ep)
        S[m] = camera(t["x_before"][m])
    return S

if __name__ == "__main__":
    t = load(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    S = cameras(t)
    np.set_printoptions(linewidth=250, precision=1, suppress=True)
    m = np.flatnonzero(t["episode"] == 2)
    print(np.c_[t["step"][m], t["x_before"][m], S[m], t["x_before"][m] - S[m]][:70])

def build_pano(t, S, width=3400, rows=slice(0, 84)):
    """Median background in world coordinates (1 world px per column)."""
    pics = t["picture"]
    # dedupe identical (episode, S, x) frames so stuck periods do not dominate
    key = np.c_[t["episode"], np.round(S * 4), t["x_before"]]
    _, first = np.unique(key, axis=0, return_index=True)
    cols = (np.arange(84) + 0.5) * SC
    buckets = [[] for _ in range(width)]
    for i in first:
        wx = np.round(S[i] + cols).astype(int)
        for c in range(84):
            if 0 <= wx[c] < width: buckets[wx[c]].append(pics[i][:, c])
    P = np.full((84, width), np.nan, np.float32)
    cnt = np.zeros(width, int)
    for x, b in enumerate(buckets):
        if b:
            P[:, x] = np.median(np.stack(b, 0), axis=0); cnt[x] = len(b)
    # fill holes from the nearest filled column
    filled = np.flatnonzero(cnt > 0)
    for x in np.flatnonzero(cnt == 0):
        if len(filled) and x < filled.max() and x > filled.min():
            P[:, x] = P[:, filled[np.abs(filled - x).argmin()]]
    return P, cnt

def bg_for(P, S):
    wx = np.clip(np.round(S + (np.arange(84) + 0.5) * SC).astype(int), 0, P.shape[1] - 1)
    return P[:, wx]

def refine(t, S, P, span=8, step=0.5):
    S2 = S.copy()
    offs = np.arange(-span, span + 1e-9, step)
    for i in range(len(S)):
        p = t["picture"][i].astype(np.float32)
        best, bo = None, 0.0
        for o in offs:
            if S[i] + o < 0: continue
            b = bg_for(P, S[i] + o)
            d = np.minimum(np.abs(p[11:] - b[11:]), 30.0)
            c = np.nanmean(d)
            if best is None or c < best - 1e-6: best, bo = c, o
        S2[i] = S[i] + bo
    return S2

def fg_diff(p, P, S, deltas=(-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)):
    """Pixelwise smallest |picture - background| over small camera shifts (robust to sub-pixel misalignment)."""
    p = p.astype(np.float32)
    d = None
    for dl in deltas:
        e = np.abs(p - bg_for(P, S + dl))
        d = e if d is None else np.minimum(d, e)
    d = np.nan_to_num(d, nan=0.0)
    d[:11] = 0
    return d

def solid_mask(P, S):
    """Background that is not sky above row 60 (blocks, clouds, pipes): Mario cannot be drawn in front of it."""
    b = bg_for(P, S)
    m = np.abs(np.nan_to_num(b, nan=137.0) - 137.0) > 6
    m[60:] = False
    return m

def find_mario(p, P, S, x):
    """Returns (top row, left col, score) of the 6x5 window with the most foreground near Mario's expected column."""
    d = np.minimum(fg_diff(p, P, S), 40.0)
    d[solid_mask(P, S)] = 0
    mc = (x - S) / SC
    best = (-1.0, 0, 0)
    for c in range(max(int(round(mc)) - 1, 0), min(int(round(mc)) + 5, 79)):
        col = d[:, c:c + 5].sum(1)
        win = np.convolve(col, np.ones(6), "valid")       # win[r] = rows r..r+5
        r = int(win[12:70].argmax()) + 12
        if win[r] > best[0]: best = (float(win[r]), r, c)
    return best[1], best[2], best[0]

def match_cost(p, P, S):
    d = np.minimum(np.abs(p[11:] - bg_for(P, S)[11:]), 30.0)
    return np.nanmean(d)

def refine_seq(t, S_init, P):
    """Camera per picture, searched forward in time: it never moves left and never moves more than Mario did."""
    S = S_init.copy()
    for ep in np.unique(t["episode"]):
        m = np.flatnonzero(t["episode"] == ep)
        xs = t["x_before"][m]
        prev = None
        for k, i in enumerate(m):
            p = t["picture"][i].astype(np.float32)
            if prev is None:
                cands = np.arange(0, max(0.0, xs[0] - 60.0) + 0.26, 0.5)
            else:
                dx = max(xs[k] - xs[k - 1], 0)
                cands = prev + np.arange(0, dx + 1.01, 0.25)
            costs = [match_cost(p, P, c) for c in cands]
            prev = float(cands[int(np.argmin(costs))])
            S[i] = prev
    return S

def track_all(t, P, S):
    """Per picture: Mario's top row, left col, score; nearest other moving thing ahead/behind near the ground."""
    n = len(S)
    M = np.zeros((n, 3)); E = np.full((n, 3), np.nan)
    for i in range(n):
        p = t["picture"][i]
        d = np.minimum(fg_diff(p, P, S[i]), 40.0)
        d[solid_mask(P, S[i])] = 0
        d[:26] = 0
        mc = (t["x_before"][i] - S[i]) / SC
        best = (-1.0, 0, 0)
        for c in range(max(int(round(mc)) - 1, 0), min(int(round(mc)) + 5, 79)):
            win = np.convolve(d[:, c:c + 5].sum(1), np.ones(6), "valid")
            r = int(win[20:70].argmax()) + 20
            if win[r] > best[0]: best = (float(win[r]), r, c)
        M[i] = (best[1], best[2], best[0])
        # other things: remove Mario's window, then the strongest 6x5 window in rows 56..73
        d2 = d.copy(); d2[max(best[1] - 1, 0):best[1] + 8, max(best[2] - 2, 0):best[2] + 7] = 0
        d2[74:] = 0
        band = d2[54:74]
        w = np.stack([np.convolve(band[:, c:c + 5].sum(1), np.ones(6), "valid") for c in range(80)], 1)
        r, c = np.unravel_index(w.argmax(), w.shape)
        E[i] = (r + 54, c, w[r, c])
    return M, E
