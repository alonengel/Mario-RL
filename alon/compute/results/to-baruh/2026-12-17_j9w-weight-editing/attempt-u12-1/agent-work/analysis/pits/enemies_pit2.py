"""Moving objects (Goombas) near Mario in the brick / pit-2 / beyond region, both calls (same algorithm as
work/analysis/enemies/enemy_table.py, re-implemented here so nothing is written outside this area).
Background = static panorama (state/camlib.py) with exact cameras; object pixels = |picture - background| > 22
outside unstable pixels and outside Mario's box, rows 14..73; columns with >= 2 object pixels grouped into runs.
Prints, for every decision with x in [XLO, XHI], the objects as [level-x offset from Mario's x, rows top-bottom, pixels].
Usage: python enemies_pit2.py CALL [EP] [XLO] [XHI]"""
import sys
import numpy as np
from pitlib import load, SHORT, ROOT

sys.path.insert(0, str(ROOT / "work" / "analysis" / "state"))
from camlib import Panorama, R0, prev_index  # noqa: E402

call = int(sys.argv[1])
only = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "all" else None
xlo = int(sys.argv[3]) if len(sys.argv) > 3 else 1230
xhi = int(sys.argv[4]) if len(sys.argv) > 4 else 1560
T, S = 22.0, 256 / 84
res, tr, z = load(call)
ep, st, xb = tr["episode"], tr["step"], tr["x_before"].astype(np.int64)
pic = tr["picture"]
cam = z["camera_x"].astype(np.int64)
prev = prev_index(ep, st)
hasp = prev >= 0
xp = np.where(hasp, xb[np.maximum(prev, 0)], xb)
excl = (np.minimum(xb, xp) - 10, np.maximum(xb, xp) + 26)
key = ep * 10**9 + cam * 10**4 + xb
_, u = np.unique(key, return_index=True)
pano = Panorama(int(cam.max() + 400)).build(pic, cam, excl, np.sort(u))
sel = np.flatnonzero((xb >= xlo) & (xb <= xhi) & ((ep == only) if only is not None else True))
last = None
for i in sel:
    if last != ep[i]:
        print(f"--- call {call} ep {ep[i]}")
        last = ep[i]
    c = int(cam[i])
    bg, exact, unst = pano.background(c)
    p = pic[i, R0:].astype(np.float64)
    obj = (np.abs(p - bg) > T) & ~unst
    obj[:2] = False
    obj[73 - R0 + 1:] = False
    if z["found"][i]:
        mc = z["mario_col"][i]
        t, b = z["mario_row_top"][i] - R0, z["mario_row_bottom"][i] - R0
        obj[max(t - 2, 0):b + 2, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = False
    colcount = obj.sum(0)
    cols = np.flatnonzero(colcount >= 2)
    objs = []
    if len(cols):
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 2) + 1)
        for r in runs:
            rr = np.flatnonzero(obj[:, r].any(1))
            n = int(obj[:, r].sum())
            if n < 4:
                continue
            lx = c + r[0] * S
            objs.append(f"[{lx - xb[i]:+5.0f} r{rr[0] + R0}-{rr[-1] + R0} n{n}]")
    print(f"  s{st[i]:4d} x {xb[i]:5d} feet {z['mario_row_bottom'][i]:3d} {SHORT[tr['action'][i]]:4s}{'*' if tr['random'][i] else ' '} "
          + " ".join(objs))
