"""Row sets for the pair analysis, built from the state tables + the Goomba detector (calls 0-3).

pair_rows(call) -> dict with arrays over the call's valid rows (cache order):
  idx (trace row), x, ep, step, ft (feet row), gnd (on ground or feet row 70-74 and not rising), jA (can jump: a_held_prev==0),
  aheld (a_held_prev), dc1, dc2 (centre distance of the first/second Goomba ahead, nan if none), zone label:
  'PAIR' = post-pit-2 approach x 1424-1545 in an arrival game before it passes the first Goomba,
  'G34'  = between pipes 3 and 4, x 740-900,
  'G1'   = first Goomba x 200-330, 'OTHER' otherwise.
"""
import numpy as np
from pairlib import load, HERE
from goomba import goombas

ARR = {0: [2], 1: [5], 2: [6, 10, 11, 21, 24, 26], 3: [0, 2, 6, 13, 15, 23]}


def pair_rows(call, with_goombas=True, zone_only=False):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    rows = c["rows"]
    n = len(rows)
    x = tr["x_before"][rows].astype(int)
    ep = tr["episode"][rows]
    st = tr["step"][rows]
    ft = z["mario_row_bottom"][rows]
    dy = z["dy"][rows]
    gnd = z["on_ground"][rows].astype(bool) | ((ft >= 70) & (ft <= 74) & ~(z["ascending"][rows].astype(bool)))
    aheld = z["a_held_prev"][rows]
    dc1 = np.full(n, np.nan)
    dc2 = np.full(n, np.nan)
    zone = np.array(["OTHER"] * n, dtype=object)
    zone[(x >= 200) & (x <= 330)] = "G1"
    zone[(x >= 740) & (x <= 900)] = "G34"
    pz = (x >= 1424) & (x <= 1545)
    zone[pz] = "PAIR"
    zone[(x > 1545) & (x <= 1700)] = "POST"
    if with_goombas:
        sel = np.arange(n)
        if zone_only:
            sel = np.flatnonzero((zone == "PAIR") | (zone == "G34") | (zone == "POST"))
        for k in sel:
            i = rows[k]
            gs = goombas(tr["picture"][i], int(z["camera_x"][i]), z["mario_col_pred"][i])
            ahead = [cx - x[k] - 8 for cx, nb, nd in gs if cx - x[k] - 8 > -12]
            if ahead:
                dc1[k] = ahead[0]
            if len(ahead) > 1:
                dc2[k] = ahead[1]
    return dict(idx=rows, x=x, ep=ep, step=st, ft=ft, dy=dy, gnd=gnd, aheld=aheld, dc1=dc1, dc2=dc2, zone=zone,
                q=c["q"], h=c["h"], pre=c["pre"], action=tr["action"][rows], random=tr["random"][rows],
                rq=tr["q"][rows], z=z, tr=tr, res=res)
