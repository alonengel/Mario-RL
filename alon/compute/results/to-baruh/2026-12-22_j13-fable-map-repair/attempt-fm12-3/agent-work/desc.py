"""State descriptors computed from the maps (for understanding only)."""
import numpy as np


def describe(pic):
    """pic (13,16) -> dict of simple facts about the newest map."""
    ms = np.argwhere(pic == 3)
    d = dict(mr=-1, mc=-1, ground=False, e_dx=99, e_any=99, wall_dx=99, wall_h=0, pit_dx=99, pit_w=0, e_left=99)
    if len(ms) == 0:
        return d
    mr, mc = ms[ms[:, 0].argmax()]  # lowest Mario cell (feet)
    d["mr"], d["mc"] = int(mr), int(mc)
    d["ground"] = bool(mr + 1 <= 12 and pic[mr + 1, mc] == 1)
    es = np.argwhere(pic == 2)
    for r, c in es:
        dx = c - mc
        if dx > 0 and abs(r - mr) <= 1:
            d["e_dx"] = min(d["e_dx"], int(dx))
        if dx > 0:
            d["e_any"] = min(d["e_any"], int(dx))
        if dx <= 0 and abs(r - mr) <= 1:
            d["e_left"] = min(d["e_left"], int(-dx))
    for dx in range(1, 16 - mc):
        if pic[mr, mc + dx] == 1:
            d["wall_dx"] = dx
            h = 0
            while mr - h >= 0 and pic[mr - h, mc + dx] == 1:
                h += 1
            d["wall_h"] = h
            break
    for dx in range(1, 16 - mc):
        if pic[11, mc + dx] == 0 and pic[12, mc + dx] == 0:
            d["pit_dx"] = dx
            wd = 0
            while mc + dx + wd < 16 and pic[11, mc + dx + wd] == 0:
                wd += 1
            d["pit_w"] = wd
            break
    return d


def describe_all(t):
    pics = t["picture"]
    keys = ["mr", "mc", "ground", "e_dx", "e_any", "wall_dx", "wall_h", "pit_dx", "pit_w", "e_left"]
    out = {k: [] for k in keys}
    for p in pics:
        d = describe(p)
        for k in keys:
            out[k].append(d[k])
    out = {k: np.asarray(v) for k, v in out.items()}
    ep, st = t["episode"], t["step"]
    prev_ok = np.zeros(len(pics), bool)
    prev_ok[1:] = (ep[1:] == ep[:-1]) & (st[1:] == st[:-1] + 1)
    dr = np.zeros(len(pics), int)
    dr[1:] = out["mr"][1:] - out["mr"][:-1]
    dr[~prev_ok] = 0
    out["dr"] = dr           # >0: moved down since the previous frame
    out["prev_ok"] = prev_ok
    pa = np.full(len(pics), -1)
    pa[1:] = t["action"][:-1]
    pa[~prev_ok] = -1
    out["prev_action"] = pa
    return out
