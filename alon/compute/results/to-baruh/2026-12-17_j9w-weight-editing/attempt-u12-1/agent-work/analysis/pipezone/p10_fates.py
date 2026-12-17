"""Per game, both calls: step of first arrival at each pipe base / first crossing of each pipe, and the end.
Crossing pipe k = first x_before > left edge + 4 (on top of it or beyond); base arrival = first on-ground row at the
blocking x (+-2). Prints call 0 | call 1 side by side.
Usage: python p10_fates.py"""
import numpy as np
from pzc import load, PIPES

calls = {c: load(c) for c in (0, 1)}


def fate(call, e):
    res, tr, z = calls[call]
    m = np.flatnonzero(tr["episode"] == e)
    xb = tr["x_before"][m]
    st = tr["step"][m]
    og = z["on_ground"][m]
    out = []
    for name, px, bx, h in PIPES[1:]:
        base = np.flatnonzero((np.abs(xb - bx) <= 2) & og & (z["mario_row_bottom"][m] >= 66))
        cross = np.flatnonzero(xb > px + 4)
        b = st[base[0]] if base.size else -1
        cr = st[cross[0]] if cross.size else -1
        wait = ""
        if base.size and cross.size and base[0] < cross[0]:
            wait = f"(base {st[cross[0]] - st[base[0]]:3d})"
        out.append(f"{name}: base {b:4d} cross {cr:4d} {wait:10s}")
    r = res["episodes"][e]
    return " ".join(out) + f" | {r['end']} {r['max_x']} len {r['length']}"


for e in range(30):
    print(f"ep {e:2d} c0 {fate(0, e)}")
    print(f"      c1 {fate(1, e)}")
