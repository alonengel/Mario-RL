"""Builder, version 2 (weights designed by hand, filled in by this script; see build.py for the layer layout).

Layer 1: ladders ReLU(p_i - g) on NPC fixed axes (p = V (code - mu)).
Layer 2: place cells b = ReLU(rho2 - |p - m|^2) of three kinds, plus the dither units.
   'A' cells (weight -KC): precise, rho2 = 1.64, in zones where A must be held.  An A zone is "detected":
        the zone reaches REACH = 1.2 code units beyond its outermost centres, so the first/last centre sits
        REACH inside the zone ends.
   'P' cells (weight +KC): precise "run" cells, only next to the few boundaries that must be exact; there the
        boundary is the plane half-way between the P centre and the A centre (both 0.8 from the boundary).
   'N' cells (weight +0.05): broad "run" cells (rho2 = 12) that only have to beat the dither inside known run zones.
Output: Q[4] = 0, Q[3] = sum(weights * cells) + dither in [-0.08, 0.02]; where no cell is active (places never
        recorded) the dither decides: A in ~80% of the decisions.
Blink of the "?" blocks: a cell centre at scroll s is copied along the recorded blink displacement D(s).
"""
import numpy as np

from placetab import interp

NPC = 7
KC = 20.0
RHO2 = 1.64
ARC = 1.6
REACH = 1.2
RHO2_N = 12.0
ARC_N = 4.0
W_N = 0.05       # weight of the broad run cells: enough to beat the dither (0.08), far below the A cells (20)
STACK = 1.4       # largest spacing of the copies along the blink displacement (precise cells)
RHO2_H = 3.0      # 'H' cells: coarse A cells for the inside of a hold zone (no exact boundary needed)
ARC_H = 2.6
STACK_H = 2.2


def ladders(lo, hi, fine=0.5, coarse=(2.0, 4.0, 8.0)):
    out = []
    for a, b in zip(lo, hi):
        inner = np.arange(a, b + 1e-9, fine)
        left = [a - c for c in np.cumsum(coarse)][::-1]
        right = [inner[-1] + c for c in np.cumsum(coarse)]
        out.append(np.array(left + list(inner) + right))
    return out


def arc_of(grid, base, cnt, mu, V, a, b):
    fine = np.arange(a, b + 1e-9, 0.5)
    code = (interp(grid, base, cnt, fine) - mu) @ V.T
    arc = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(code, axis=0) ** 2).sum(1)))])
    return fine, arc


def spread(L, first, last, step):
    """Positions from `first` to L - `last`, at most `step` apart; one in the middle if the zone is too short."""
    if L <= first + last:
        return [L / 2]
    n = int(np.ceil((L - first - last) / step))
    if n == 0:
        return [first] if abs(first - (L - last)) < 1e-9 else [first, L - last]
    return [first + j * (L - first - last) / n for j in range(n + 1)]


def make_cells(zones, grid, base, D, cnt, mu, V):
    """zones: list of (s_from, s_to, kind), kind in 'A', 'P', 'N'.  Returns list of dicts (code, weight, rho2, s, kind)."""
    lengths = [arc_of(grid, base, cnt, mu, V, a, b)[1][-1] for a, b, _ in zones]
    cells = []
    for zi, (a, b, kind) in enumerate(zones):
        fine, arc = arc_of(grid, base, cnt, mu, V, a, b)
        L = arc[-1]
        left = zones[zi - 1][2] if zi > 0 else None
        right = zones[zi + 1][2] if zi + 1 < len(zones) else None

        def edge(other, zj):
            """Distance of the outermost precise centre from a boundary between a precise A and a precise P zone:
            the same on both sides (so the boundary is the plane half-way), at most ARC/2, at most a quarter of
            either zone."""
            return min(ARC / 2, L / 4, lengths[zj] / 4)

        rho2 = RHO2
        short = False
        if kind == "X":
            continue
        if kind == "A":
            first = edge(left, zi - 1) if left == "P" else REACH
            last = edge(right, zi + 1) if right == "P" else REACH
            if right is None or right == "H":
                last = 0.0
            if L < first + last:
                if left == "P" or right == "P":
                    # keep the centre next to the precise boundary; the other end is reached by the cell radius
                    targets = [first] if left == "P" else [L - last]
                else:
                    targets = [L / 2]
                    rho2 = max((L / 2) ** 2 + (RHO2 - REACH ** 2), 0.6)
                short = True
            else:
                targets = spread(L, first, last, ARC)
                short = L < 2.4
            w = -KC
        elif kind == "H":
            targets = spread(L, min(1.3, L / 2), min(1.7, L / 2), ARC_H)
            rho2 = RHO2_H
            w = -KC
        elif kind == "P":
            e0 = edge(left, zi - 1) if left == "A" else ARC / 2
            e1 = edge(right, zi + 1) if right == "A" else ARC / 2
            targets = spread(L, e0, e1, ARC)
            w = KC
        else:
            targets = spread(L, min(ARC_N / 2, L / 2), min(ARC_N / 2, L / 2), ARC_N)
            rho2 = RHO2_N
            w = W_N
        for tg in targets:
            s = float(np.interp(tg, arc, fine))
            m0 = interp(grid, base, cnt, np.array([s]))[0]
            d = interp(grid, D, np.ones(len(grid)), np.array([s]))[0]
            nd = float(np.sqrt((d ** 2).sum()))
            if kind == "N":
                fs = (0.35,) if nd < 2.5 else (0.2, 0.8)
            elif kind == "H":
                n = max(int(np.ceil(nd / STACK_H)), 1)
                fs = (0.35,) if n == 1 else tuple(0.1 + 0.8 * j / (n - 1) for j in range(n))
            elif nd < 0.7:
                fs = (0.35,)
            else:
                n = int(np.ceil(nd / (1.0 if short else STACK))) + 1
                fs = tuple(j / (n - 1) for j in range(n))
            for f in fs:
                cells.append({"code": m0 + f * d, "w": w, "rho2": rho2, "s": s, "kind": kind, "f": f, "nd": nd})
    return cells


def build(base_w, mu, V, knots, cells, dither_duty=0.8, dither_units=16, bands=()):
    """bands: list of dicts (origin, direction (32,), t1, t2, delta, centre (32,), r2, weight).
    A band is a "release" detector for one place where the code moves too slowly for cells:
    u = direction . (code - origin);  f(u) = 1 for t1 + delta < u < t2, 0 outside (t1, t2 + delta)  [4 units in layer 1]
    g = ReLU(r2 - |p - p(centre)|^2 - 1.5 r2 (1 - f))  [1 unit in layer 2]: > 0 only near `centre` and inside the band."""
    w = {k: v.copy() for k, v in base_w.items()}
    for k in ("1.weight", "1.bias", "3.weight", "3.bias", "5.weight", "5.bias"):
        w[k] = np.zeros_like(w[k], dtype=np.float64)
    V = V[:NPC]
    unit = []
    for i, g in enumerate(knots):
        for gj in g:
            j = len(unit)
            w["1.weight"][j] = V[i]
            w["1.bias"][j] = -V[i] @ mu - gj
            unit.append((i, gj))
    n_lad = len(unit)
    band_units = []
    for bd in bands:
        j0 = n_lad + 4 * len(band_units)
        for q, (t, off) in enumerate(((bd["t1"], 0.0), (bd["t1"], 1.0), (bd["t2"], 0.0), (bd["t2"], 1.0))):
            w["1.weight"][j0 + q] = bd["direction"] / bd["delta"]
            w["1.bias"][j0 + q] = -(bd["direction"] @ bd["origin"] + t) / bd["delta"] - off
        band_units.append(j0)
    n1 = n_lad + 4 * len(band_units)
    assert n1 <= 256, n1
    sq = np.zeros(n1)
    lin = np.zeros((NPC, n1))
    const_sq = 0.0
    const_lin = np.zeros(NPC)
    j = 0
    for i, g in enumerate(knots):
        slopes = g[:-1] + g[1:]
        d = np.diff(np.concatenate([[0.0], slopes]))
        sq[j:j + len(g) - 1] = d
        const_sq += g[0] ** 2
        lin[i, j] = 1.0
        const_lin[i] = g[0]
        j += len(g)
    K = len(cells) + len(bands)
    assert K + dither_units <= 256, (K, dither_units)
    for q, bd in enumerate(bands):
        k = len(cells) + q
        m = (bd["centre"] - mu) @ V.T
        big = 1.5 * bd["r2"]
        w["3.weight"][k, :n1] = -sq + 2.0 * (m @ lin)
        w["3.weight"][k, band_units[q]:band_units[q] + 4] = big * np.array([1.0, -1.0, -1.0, 1.0])
        w["3.bias"][k] = bd["r2"] - (m ** 2).sum() - const_sq + 2.0 * (m @ const_lin) - big
        w["5.weight"][3, k] = bd["weight"]
    for k, c in enumerate(cells):
        m = (c["code"] - mu) @ V.T
        w["3.weight"][k, :n1] = -sq + 2.0 * (m @ lin)
        w["3.bias"][k] = c["rho2"] - (m ** 2).sum() - const_sq + 2.0 * (m @ const_lin)
        w["5.weight"][3, k] = c["w"]
    # dither: triangle waves of p_1 and p_2 (teeth 0.5 high), folded to teeth of 1/16
    tri = np.zeros(n1)
    j = 0
    for i, g in enumerate(knots):
        if i < 2:
            inner = np.arange(3, len(g) - 3)
            a = np.array([1.0] + [2.0 * (-1) ** q for q in range(1, len(inner))])
            a[-1] = a[-1] / 2.0
            tri[j + inner] = a
        j += len(g)
    H = 1.0 / dither_units
    a2 = np.array([1.0] + [2.0 * (-1) ** q for q in range(1, dither_units)])
    for q in range(dither_units):
        w["3.weight"][K + q, :n1] = tri
        w["3.bias"][K + q] = -H * q
        w["5.weight"][3, K + q] = 0.1 / H * a2[q]      # dither height 0.1
    w["5.bias"][:] = -100.0
    w["5.bias"][4] = 0.0
    w["5.bias"][3] = -0.1 * dither_duty                 # dither in [-0.08, 0.02]
    info = {"n1": n1, "cells": K, "bands": len(bands), "A": sum(c["kind"] == "A" for c in cells),
            "P": sum(c["kind"] == "P" for c in cells), "N": sum(c["kind"] == "N" for c in cells),
            "H": sum(c["kind"] == "H" for c in cells)}
    return {k: v.astype(np.float32) for k, v in w.items()}, info


def check(w, info, zones, calls, cal):
    """Run forward() on the recorded pictures and compare the chosen button with the zone table."""
    import torch
    from mario_tool import forward
    from scroll import scroll_of
    from util import load_trace

    tw = {k: torch.from_numpy(v) for k, v in w.items()}
    rows = []
    for call in calls:
        t = load_trace(call)
        tr = dict(np.load(f"work/track_{call:03d}.npz"))
        s = np.maximum(scroll_of(t, tr, phase0=float(cal[0]), sign=float(cal[1])), 0.0)
        pic, ep = t["picture"], t["episode"]
        first = np.r_[0, np.flatnonzero(np.diff(ep)) + 1]
        start = np.zeros(len(ep), int)
        start[first] = first
        start = np.maximum.accumulate(start)
        idx = np.arange(len(ep))
        st = np.stack([pic[np.maximum(idx - k, start)] for k in (3, 2, 1, 0)], axis=1)
        qs, hs = [], []
        with torch.no_grad():
            for i0 in range(0, len(st), 4000):
                q, hid = forward(tw, torch.from_numpy(st[i0:i0 + 4000]))
                qs.append(q.numpy())
                hs.append(hid.numpy())
        q, hid = np.concatenate(qs), np.concatenate(hs)
        ok = np.abs(hid[:, :32] - t["hidden"][:, :32]).max(1) < 1e-3
        rows.append((s[ok], q[ok].argmax(1), hid[ok][:, 32 + 256: 32 + 256 + info["cells"]], np.full(ok.sum(), call)))
    s = np.concatenate([r[0] for r in rows])
    act = np.concatenate([r[1] for r in rows])
    cells = np.concatenate([r[2] for r in rows])
    got = np.where(act == 4, "A", "N")
    active = (cells > 0.05).any(1)
    print("rows", len(s), " rows with an active cell:", round(float(active.mean()), 4))
    for a, b, kind in zones:
        m = (s >= a) & (s < b)
        if not m.sum() or kind == "X":
            continue
        lab = "A" if kind in ("A", "H") else "N"
        inner = m & (s >= a + 3) & (s < b - 3)
        print(f"zone {a:6.0f}-{b:6.0f} {kind}: rows {m.sum():5d}  agree {float((got[m] == lab).mean()):.3f}"
              f"  away from the edges {float((got[inner] == lab).mean()) if inner.sum() else float('nan'):.3f}"
              f"  cell active {float(active[m].mean()):.3f}")
    return s, got
