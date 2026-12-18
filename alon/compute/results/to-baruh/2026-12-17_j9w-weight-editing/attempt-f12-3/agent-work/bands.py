"""Hand-built 'band' units on the no-scroll level s = pre349 + pre322 (the two steadiest no-scroll units).

A band [a, b] with 1-wide ramps uses four spare hidden units, each relu(s - t) for t = a, a+1, b, b+1
(7.weight row = row349 + row322, 7.bias = bias349 + bias322 - t).  Their output weights (-k, +k, +k, -k)
give a trapezoid: 0 below a, -k between a+1 and b, 0 again above b+1.  The trapezoid is added to chosen actions."""
import numpy as np

SRC = (349, 322)


def add_band(w, units, a, b, k, actions):
    """units: 4 spare hidden units. Subtract k from Q[actions] while a+1 <= s <= b (ramps of width 1 outside)."""
    W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
    row = (W7[SRC[0]].astype(np.float64) + W7[SRC[1]].astype(np.float64)).astype(np.float32)
    bias = float(b7[SRC[0]]) + float(b7[SRC[1]])
    for u, t, sign in zip(units, (a, a + 1, b, b + 1), (-1, +1, +1, -1)):
        W7[u] = row
        b7[u] = np.float32(bias - t)
        W9[:, u] = 0
        for act in actions:
            W9[act, u] = np.float32(sign * k)
    return w


def spare_units(base, n, skip=()):
    """hidden units that never fire in any recorded trace and still have their tiny initial weights."""
    import glob
    ever = np.zeros(512, bool)
    for f in glob.glob("log/calls/*/trace.npz"):
        with np.load(f) as z:
            ever |= (z["hidden"] > 0).any(0)
    norm = np.linalg.norm(base["7.weight"], axis=1)
    cand = [int(u) for u in np.argsort(norm) if not ever[u] and norm[u] < 0.7 and u not in skip]
    return cand[:n]
