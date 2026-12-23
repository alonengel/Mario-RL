"""Blink phase of the ?-blocks, read from the coin icon in the status bar (same palette cycle, always on screen)."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *


def find_pixel():
    t = load_trace(1)
    m = np.flatnonzero((t["episode"] == 3) & (t["x_before"] == 434))
    p = t["picture"][m, :12, :].astype(float)
    var = p.std(0)
    r, c = np.unravel_index(var.argmax(), var.shape)
    return int(r), int(c), p[:, r, c]


R, C = 8, 30


def phase_value(pictures):
    """brightness of the coin icon pixel: high = light phase, low = dark"""
    return pictures[:, R, C].astype(float)


if __name__ == "__main__":
    r, c, v = find_pixel()
    print("most varying status-bar pixel:", r, c, "values over time:", v.astype(int).tolist()[:40])


R, C = 9, 29


def phases(t):
    """blink phase 0..11 of every recorded decision: 0-5 light, 6-7 medium, 8-9 dark, 10-11 medium (of the newest picture)"""
    v = t["picture"][:, R, C].astype(float)
    ep = t["episode"]; st = t["step"]
    ph = np.full(len(v), -1)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        vv = v[m]
        dark = vv < 95
        first = np.flatnonzero(dark[1:] & ~dark[:-1]) + 1     # first dark decision of a cycle
        if len(first) == 0:
            continue
        # the cycle is exactly 12 decisions: one anchor fixes the whole game
        off = (8 - st[m][first[0]]) % 12
        ph[m] = (st[m] + off) % 12
    return ph
