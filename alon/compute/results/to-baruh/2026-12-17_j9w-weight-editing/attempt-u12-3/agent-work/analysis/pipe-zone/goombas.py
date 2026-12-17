"""Find walking Goombas in the zone pictures: their black feet make picture row 72 (ground surface) darker than 75,
with a dark body (< 108) 2-4 rows above. Level x of the Goomba = scroll + col*3.0476 (same units as Mario's x_before,
calibrated so that a Goomba touching Mario from the right has offset ~ +8..+14).
Writes goombas.npz: for every trace row an array of up to 4 Goomba offsets (goomba_x - mario_x), nan if none.
python work/analysis/pipe-zone/goombas.py [EP FROM TO]  (with arguments: print offsets for that range)"""
import sys

import numpy as np

from mario_pos import PX
from pz import HERE, SHORT, load_trace


def find(pic):
    p = pic.astype(int)
    dark_feet = p[72] < 75
    cols = np.flatnonzero(dark_feet)
    groups = []
    for c in cols:
        if groups and c - groups[-1][-1] <= 2:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        a, b = max(0, g[0] - 3), min(84, g[-1] + 4)
        body = p[67:71, a:b]
        if (body < 108).sum() >= 2:
            out.append(float(np.mean(g)))
    return out


def main():
    t, _ = load_trace(0)
    mp = np.load(HERE / "mario_pos.npz")
    n = len(t["episode"])
    off = np.full((n, 4), np.nan)
    gx = np.full((n, 4), np.nan)
    sel = np.flatnonzero(np.isfinite(mp["scroll"]))
    for i in sel:
        gs = find(t["picture"][i])
        for k, c in enumerate(gs[:4]):
            # Goomba feet centre column -> level x of its left edge (16 px sprite; feet centre ~ +8 px)
            lx = mp["scroll"][i] + c * PX - 6
            gx[i, k] = lx
            off[i, k] = lx - t["x_before"][i]
    np.savez(HERE / "goombas.npz", off=off, gx=gx)
    if len(sys.argv) > 1:
        e, a0, a1 = map(int, sys.argv[1:4])
        rows = np.flatnonzero(t["episode"] == e)
        for p in range(a0, min(a1, len(rows))):
            i = rows[p]
            o = off[i][np.isfinite(off[i])]
            print(f"pos {p} x {t['x_before'][i]} {SHORT[t['action'][i]]:4s} top {mp['top'][i]} goomba offsets {np.round(o).astype(int).tolist()}")


if __name__ == "__main__":
    main()
