"""Tables of the recorded code as a function of the scroll position (statistics of recorded games; no fitting
of the policy).

Finding: the code is a function of the scroll position s, plus one more visible thing: the blinking of the "?"
blocks (period 12 decisions = 48 frames, phase = step mod 12).  While "?" blocks are on the screen the code moves
back and forth along one direction D(s):

    code(s, phase) ~= m_base(s) + a(phase) * D(s),      a = BLINK[phase] in 0 .. 1

m_base(s): mean code at scroll s when the blocks are in their long bright state (a = 0);
D(s)     : displacement at the darkest state of the blink.
Both are plain conditional means of recorded codes, linearly interpolated along s inside every game.
"""
import sys

import numpy as np

sys.path.insert(0, "work")
from scroll import scroll_of
from util import load_trace

# blink profile by (step mod 12), measured from the recorded residuals, scaled to 0 (bright) .. 1 (darkest)
BLINK = np.array([0.44, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.38, 0.57, 0.92, 1.0, 0.68])


def load_calls(calls):
    """Concatenated rows of several calls: scroll, code, step, game id (unique over calls), x."""
    out = {"s": [], "c": [], "step": [], "game": [], "x": []}
    cal = np.load("work/scrollcal.npy")
    for call in calls:
        t = load_trace(call)
        tr = dict(np.load(f"work/track_{call:03d}.npz"))
        out["s"].append(scroll_of(t, tr, phase0=float(cal[0]), sign=float(cal[1])))
        out["c"].append(t["hidden"][:, :32].astype(np.float64))
        out["step"].append(t["step"])
        out["game"].append(t["episode"] + 1000 * call)
        out["x"].append(t["x_before"])
    return {k: np.concatenate(v) for k, v in out.items()}


def table(s, c, game, grid):
    """Average over games of the code interpolated along the scroll onto `grid`."""
    step = grid[1] - grid[0]
    acc = np.zeros((len(grid), c.shape[1]))
    cnt = np.zeros(len(grid))
    for g in np.unique(game):
        idx = np.flatnonzero(game == g)
        se, ce = s[idx], c[idx]
        for a in range(len(idx) - 1):
            s0, s1 = se[a], se[a + 1]
            if s1 - s0 > 16 or s1 < s0:
                continue
            if s1 - s0 < 1e-6:
                ks = np.flatnonzero(np.abs(grid - s0) < step / 2)
                acc[ks] += ce[a]
                cnt[ks] += 1
                continue
            ks = np.flatnonzero((grid >= s0) & (grid < s1))
            f = ((grid[ks] - s0) / (s1 - s0))[:, None]
            acc[ks] += (1 - f) * ce[a] + f * ce[a + 1]
            cnt[ks] += 1
    ok = cnt > 0
    tab = np.zeros_like(acc)
    tab[ok] = acc[ok] / cnt[ok, None]
    return tab, cnt


def interp(grid, tab, cnt, s):
    ok = cnt > 0
    g, t = grid[ok], tab[ok]
    return np.stack([np.interp(s, g, t[:, d]) for d in range(t.shape[1])], axis=-1)


def place_model(calls, step=4, smax=3400, dbin=16):
    """Returns grid, m_base (G, 32), D (G, 32), cnt (G,)."""
    d = load_calls(calls)
    s, c, game = d["s"], d["c"], d["game"]
    a = BLINK[d["step"] % 12]
    grid = np.arange(0, smax + 1, step, dtype=float)
    D = np.zeros((len(grid), 32))
    for _ in range(3):
        base, cnt = table(s, c - a[:, None] * interp(grid, D, np.ones(len(grid)), s), game, grid)
        r = c - interp(grid, base, cnt, s)
        # D in bins of dbin px: mean residual at the dark phases (a >= 0.9) divided by their mean a
        edges = np.arange(0, smax + dbin, dbin, dtype=float)
        mid, val = [], []
        for lo in edges[:-1]:
            m = (s >= lo) & (s < lo + dbin) & (a >= 0.9)
            if m.sum() >= 2:
                mid.append(lo + dbin / 2)
                val.append(r[m].mean(0) / a[m].mean())
        if not mid:
            break
        mid, val = np.array(mid), np.array(val)
        D = np.stack([np.interp(grid, mid, val[:, k]) for k in range(32)], axis=-1)
        last = grid[cnt > 0].max()
        D[grid > last] = 0.0
    return grid, base, D, cnt


if __name__ == "__main__":
    calls = [int(v) for v in sys.argv[1:]]
    grid, base, D, cnt = place_model(calls)
    d = load_calls(calls)
    a = BLINK[d["step"] % 12]
    np.set_printoptions(linewidth=250, precision=2, suppress=True)
    pred0 = interp(grid, base, cnt, d["s"])
    pred1 = pred0 + a[:, None] * interp(grid, D, np.ones(len(grid)), d["s"])
    e0 = np.sqrt(((d["c"] - pred0) ** 2).sum(1))
    e1 = np.sqrt(((d["c"] - pred1) ** 2).sum(1))
    nD = np.sqrt((D ** 2).sum(1))
    for lo, hi in ((0, 1), (1, 44), (44, 100), (100, 166), (166, 238), (238, 258), (258, 354), (354, 430), (430, 526),
                   (526, 616), (616, 712), (712, 808), (808, 955), (955, 1153), (1153, 1400)):
        m = (d["s"] >= lo) & (d["s"] < hi)
        g = (grid >= lo) & (grid < hi)
        print(f"s {lo:4d}-{hi:4d} n={m.sum():4d}  distance to base table: median {np.median(e0[m]):.2f} p90 "
              f"{np.percentile(e0[m], 90):.2f} | with blink term: median {np.median(e1[m]):.2f} p90 "
              f"{np.percentile(e1[m], 90):.2f} p99 {np.percentile(e1[m], 99):.2f} | |D| mean {nD[g].mean():.2f} max {nD[g].max():.2f}")
