"""Step 1 of the locator: horizontal scroll increment between consecutive pictures of an episode.

For each consecutive pair (i-1, i) and each candidate scroll s = 0..15 screen pixels (the screen never scrolls left;
1 picture column = 256/84 = 3.05 screen px) the previous picture is shifted left by s*84/256 columns with linear
interpolation and compared with picture i (mean |difference| over rows 12-83 = everything below the HUD).
Ground texture has a 16 px period, so s in 0..15 is unambiguous.
Saves work/analysis/jump-phase/scroll.npz: inc (best s, -1 at episode start), cost (n,16), dx.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
K = 84 / 256.0


def shift_left(p, s):
    """p: (n, H, 84) float32. Returns (shifted, valid_cols) with shifted[..., c] = p[..., c + s*K]."""
    u = np.arange(84) + s * K
    c0 = np.floor(u).astype(int)
    f = (u - c0).astype(np.float32)
    ok = c0 + 1 <= 83
    c0c = np.clip(c0, 0, 83)
    c1c = np.clip(c0 + 1, 0, 83)
    out = p[..., c0c] * (1 - f) + p[..., c1c] * f
    return out, ok


def main():
    t, _ = load_trace(0)
    ep = t["episode"]
    pics = t["picture"]
    n = len(ep)
    first = np.r_[True, ep[1:] != ep[:-1]]
    cost = np.full((n, 16), np.nan, np.float32)
    rows = slice(12, 84)
    B = 1000
    for a in range(1, n, B):
        b = min(n, a + B)
        cur = pics[a:b, rows].astype(np.float32)
        prev = pics[a - 1:b - 1, rows].astype(np.float32)
        for s in range(16):
            sh, ok = shift_left(prev, s)
            d = np.abs(sh[..., ok] - cur[..., ok]).mean(axis=(1, 2))
            cost[a:b, s] = d
    cost[first] = np.nan
    inc = np.where(first, -1, np.nanargmin(np.where(first[:, None], 0, cost), axis=1))
    x = t["x_before"].astype(int)
    dx = np.r_[0, np.diff(x)]
    dx[first] = 0
    np.savez(OUT / "scroll.npz", inc=inc, cost=cost, dx=dx)
    m = ~first
    print("pairs", m.sum())
    print("scroll increment histogram:", np.bincount(inc[m], minlength=16))
    # relation to Mario's x movement
    d = inc[m] - dx[m]
    print("inc - dx histogram (clipped -16..16):", {int(k): int(v) for k, v in zip(*np.unique(np.clip(d, -16, 16), return_counts=True))})
    print("inc > max(dx,0): ", int((inc[m] > np.maximum(dx[m], 0)).sum()))
    # sharpness: best cost vs second best
    c = cost[m]
    srt = np.sort(c, axis=1)
    print("best cost percentiles", np.percentile(srt[:, 0], [5, 25, 50, 75, 95, 99]).round(2))
    print("second-best minus best percentiles", np.percentile(srt[:, 1] - srt[:, 0], [1, 5, 25, 50, 75]).round(2))


if __name__ == "__main__":
    main()
