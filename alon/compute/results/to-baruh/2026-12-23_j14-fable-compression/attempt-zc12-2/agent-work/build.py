"""Builder for the place-keyed network (weights designed by hand, filled in by this script).

What the code is: the 32 numbers are almost entirely a function of the SCROLL position of the screen
(a smooth curve in a ~6-dimensional subspace; 4 px of scroll move the code by ~0.5).  Mario and the
enemies are practically invisible in it.  So the network can only be a map  place -> buttons.

Layer 1  : coordinates p_i = V_i . (code - mu) on 7 fixed axes (the principal axes of recorded codes), each
           followed by a ladder of units ReLU(p_i - g_ij).  From a ladder any piecewise-linear function of p_i can
           be read, in particular p_i itself and an approximation of p_i^2.
Layer 2  : "place cells"  b_k = ReLU(rho2 - |p - m_k|^2), m_k = recorded mean code at scroll position s_k
           (a table of recorded statistics; no fitting).  Plus a few units for a pseudo-random "dither".
Output   : Q[4] (right+A+B) = 0;  Q[3] (right+B) = KC * sum_k y_k b_k + dither,  y_k = +1 in a "run" zone (N),
           -1 in a "hold A" zone (A).  Every other action -100.
           Where no place cell is active (places never recorded) the dither decides: A in ~80% of decisions.
"""
import numpy as np

NPC = 7
RHO2 = 1.64        # (0.8 * ARC) ** 2
KC = 20.0
ARC = 1.6          # largest code distance between neighbouring cell centres inside a zone


def ladders(lo, hi, fine=0.5, coarse=(2.0, 4.0, 8.0)):
    """Knots of the ladders: `fine` spacing inside [lo_i, hi_i], a few coarse knots outside."""
    out = []
    for a, b in zip(lo, hi):
        inner = np.arange(a, b + 1e-9, fine)
        left = [a - c for c in np.cumsum(coarse)][::-1]
        right = [inner[-1] + c for c in np.cumsum(coarse)]
        out.append(np.array(left + list(inner) + right))
    return out


def zone_centres(zones, grid, base, cnt, mu, V):
    """Scroll positions of the cell centres.  zones: list of (s_from, s_to, label), label 'A' or 'N'.

    Lengths are measured in code distance along the recorded curve.  In every zone the first and the last centre
    sit ARC/2 inside the zone ends (so the two centres next to a zone boundary are at the same distance from it and
    the boundary is the plane half-way between them); the centres in between are evenly spread, at most ARC apart.
    With RHO = 0.8 ARC a point of the curve is inside at most two cells."""
    from placetab import interp
    cs, ys = [], []
    for a, b, lab in zones:
        y = -1.0 if lab == "A" else 1.0
        fine = np.arange(a, b + 1e-9, 0.5)
        code = (interp(grid, base, cnt, fine) - mu) @ V.T
        arc = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(code, axis=0) ** 2).sum(1)))])
        L = arc[-1]
        if L <= ARC:
            targets = [L / 4, 3 * L / 4]      # a short zone gets two cells, so that it is not outvoted by its neighbours
        else:
            n = int(np.ceil((L - ARC) / ARC))
            targets = [ARC / 2 + j * (L - ARC) / n for j in range(n + 1)]
        pts = [float(np.interp(tg, arc, fine)) for tg in targets]
        cs += pts
        ys += [y] * len(pts)
    return np.array(cs), np.array(ys)


def blink_cells(cs, ys, grid, base, D, cnt):
    """One to four cells per centre, spread along the blink displacement D(s) so that every blink state is
    inside a cell."""
    from placetab import interp
    m0 = interp(grid, base, cnt, cs)
    d = interp(grid, D, np.ones(len(grid)), cs)
    codes, lab, src = [], [], []
    for k in range(len(cs)):
        n = np.sqrt((d[k] ** 2).sum())
        fs = (0.35,) if n < 0.7 else (0.15, 0.85) if n < 1.6 else (0.0, 0.5, 1.0) if n < 2.8 else (0.0, 1 / 3, 2 / 3, 1.0)
        for f in fs:
            codes.append(m0[k] + f * d[k])
            lab.append(ys[k])
            src.append(cs[k])
    return np.array(codes), np.array(lab), np.array(src)


def build(base, mu, V, knots, cell_codes, cell_y, cell_rho2=None, dither_duty=0.8):
    """Returns (weights, info).  cell_codes (K, 32): centres of the place cells; cell_y (K,): +1 run, -1 hold A."""
    w = {k: v.copy() for k, v in base.items()}
    for k in ("1.weight", "1.bias", "3.weight", "3.bias", "5.weight", "5.bias"):
        w[k] = np.zeros_like(w[k], dtype=np.float64)
    V = V[:NPC]
    # ---- layer 1: ladders
    unit = []            # (pc index, knot)
    for i, g in enumerate(knots):
        for gj in g:
            j = len(unit)
            w["1.weight"][j] = V[i]
            w["1.bias"][j] = -V[i] @ mu - gj
            unit.append((i, gj))
    n1 = len(unit)
    assert n1 <= 256, n1
    # coefficients that read  sum_i p_i^2  (piecewise linear)  and  p_i  from the ladders
    sq = np.zeros(n1)
    lin = np.zeros((NPC, n1))
    const_sq = 0.0
    const_lin = np.zeros(NPC)
    j = 0
    for i, g in enumerate(knots):
        slopes = g[:-1] + g[1:]                       # slope of t^2 between knots
        d = np.diff(np.concatenate([[0.0], slopes]))  # change of slope at every knot but the last
        sq[j:j + len(g) - 1] = d
        const_sq += g[0] ** 2
        lin[i, j] = 1.0
        const_lin[i] = g[0]
        j += len(g)
    # ---- layer 2: place cells
    m = (np.asarray(cell_codes) - mu) @ V.T                          # (K, NPC)
    ys = list(cell_y)
    rho = [RHO2] * len(ys) if cell_rho2 is None else list(cell_rho2)
    K = len(ys)
    for k in range(K):
        w["3.weight"][k, :n1] = -sq + 2.0 * (m[k] @ lin)
        w["3.bias"][k] = rho[k] - (m[k] ** 2).sum() - const_sq + 2.0 * (m[k] @ const_lin)
        w["5.weight"][3, k] = KC * ys[k]
    # ---- dither: triangle waves of p_1 and p_2 (teeth 0.5 high), folded to teeth of 1/16
    tri = np.zeros(n1)
    j = 0
    for i, g in enumerate(knots):
        if i < 2:
            inner = np.arange(3, len(g) - 3)           # the fine knots
            a = np.array([1.0] + [2.0 * (-1) ** q for q in range(1, len(inner))])
            # close the wave so that it is flat (0 or 0.5) after the last fine knot
            a[-1] = a[-1] / 2.0
            tri[j + inner] = a
        j += len(g)
    ND, H = 16, 1.0 / 16
    a2 = np.array([1.0] + [2.0 * (-1) ** q for q in range(1, ND)])
    assert K + ND <= 256, K + ND
    for q in range(ND):
        w["3.weight"][K + q, :n1] = tri
        w["3.bias"][K + q] = -H * q
        w["5.weight"][3, K + q] = 16.0 * a2[q]
    w["5.bias"][:] = -100.0
    w["5.bias"][4] = 0.0
    w["5.bias"][3] = -16.0 * dither_duty * H
    info = {"n1": n1, "cells": K, "dither_units": ND}
    return {k: v.astype(np.float32) for k, v in w.items()}, info
