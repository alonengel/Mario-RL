"""Estimate the camera scroll s = x - (Mario's left edge on screen) for every recorded decision (analysis only)."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *


def scroll_of(t, loc, good_thr=6.5):
    ep, x = t["episode"], t["x_before"].astype(np.float64)
    sx = loc[:, 1] * 256 / 84 - 8.0
    good = loc[:, 2] < good_thr
    s = np.full(len(x), np.nan)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        raw = np.where(good[m], x[m] - sx[m], np.nan)
        # camera never moves left: running maximum of the trusted estimates, gaps filled from x differences
        cur, out = 0.0, []
        for j, i in enumerate(m):
            if j > 0:
                cur = max(cur, cur + 0.0)
            if not np.isnan(raw[j]):
                cur = max(cur, raw[j]) if j > 0 else max(0.0, raw[j])
            elif j > 0:
                cur = cur + max(0.0, x[i] - x[m[j - 1]])  # tracker lost: assume the camera follows Mario
            cur = min(cur, max(0.0, float(x[m[: j + 1]].max()) - 80.0))  # no scrolling before Mario is 80 px into the screen
            out.append(max(cur, 0.0))
        s[m] = out
    return s


if __name__ == "__main__":
    call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t = load_trace(call)
    loc = np.load(f"work/loc{call:03d}.npy")
    s = scroll_of(t, loc)
    np.save(f"work/s{call:03d}.npy", s)
    m = np.flatnonzero(t["episode"] == 20)
    np.set_printoptions(linewidth=250, suppress=True, precision=0)
    print("x  :", t["x_before"][m][::6])
    print("s  :", s[m][::6])
    print("x-s:", (t["x_before"][m] - s[m])[::6])
    print("bad tracker frames:", (loc[:, 2] >= 6.5).sum(), "of", len(loc))
