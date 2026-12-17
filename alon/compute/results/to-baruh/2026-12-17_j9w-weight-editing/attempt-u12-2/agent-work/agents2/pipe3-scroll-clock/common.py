"""Shared helpers for the pipe3-scroll-clock analysis (read-only use of traces, caches and networks)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
ME = Path(__file__).resolve().parent
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
NETS = {0: ROOT / "base.npz", 1: ROOT / "log" / "steps" / "01" / "network.npz",
        2: ROOT / "log" / "steps" / "02" / "network.npz"}
CUR = ROOT / "log" / "steps" / "02" / "network.npz"
SKY = 137
COLPX = 256.0 / 84.0
ROWPX = 240.0 / 84.0


def load_w(p):
    with np.load(p) as z:
        return {k: z[k].copy() for k in z.files}


def load_call(c, feat=True):
    t = np.load(ROOT / "log" / "calls" / f"{c:03d}" / "trace.npz")
    d = {k: t[k] for k in t.files}
    if feat:
        f = np.load(ROOT / "work" / "cache" / f"feat{c:03d}.npz")
        d["feat"] = f["feat"].astype(np.float32)
        d["exact"] = f["exact"]
        d["idx"] = f["idx"]
    return d


def pre_act(w, feat):
    return feat @ w["7.weight"].T + w["7.bias"]


def qh(w, feat):
    z = pre_act(w, feat)
    h = np.maximum(z, 0)
    return h @ w["9.weight"].T + w["9.bias"], h, z


# ---------------- camera: monotone model corrected by pipe-rim landmarks (as in conv-semantics/camfix.py) -------------
RIMS = {55: [736, 912], 61: [608], 66: [448], 67: [448]}


def _runs(row):
    dark = row < 100
    out, start = [], None
    for c in range(85):
        v = dark[c] if c < 84 else False
        if v and start is None:
            start = c
        if not v and start is not None:
            out.append((start, c - start))
            start = None
    return out


def camera(d):
    pic, ep, x = d["picture"], d["episode"], d["x_before"].astype(np.int64)
    N = len(x)
    cam_model = np.zeros(N)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        cam_model[m] = np.maximum(0, np.maximum.accumulate(x[m]) - 112)
    cam_obs = np.full(N, np.nan)
    for i in range(N):
        if x[i] < 380:
            continue
        p = pic[i].astype(np.int16)
        best = None
        for r, pxs in RIMS.items():
            for (c0, ln) in _runs(p[r]):
                if ln < 8 or ln > 12 or c0 == 0 or c0 + ln >= 83:
                    continue
                left = c0 - 1
                for px in pxs:
                    cand = px - left * COLPX
                    if cam_model[i] - 45 <= cand <= cam_model[i] + 60:
                        if best is None or abs(cand - cam_model[i]) < abs(best - cam_model[i]):
                            best = cand
        if best is not None:
            cam_obs[i] = best
    # the camera lags behind x-112 when Mario walks slowly: trust the rim landmark when present (also below the
    # model), hold the last landmark-based offset otherwise, and keep the camera monotone (it never scrolls left)
    cam = cam_model.copy()
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        v = cam_model[m].copy()
        off = 0.0
        for j, i in enumerate(m):
            if not np.isnan(cam_obs[i]):
                off = cam_obs[i] - cam_model[i]
                v[j] = cam_obs[i]
            else:
                v[j] = cam_model[i] + min(off, 0.0) * (1 if x[i] >= 380 else 0)
        cam[m] = np.maximum.accumulate(v)
    return cam, cam_obs


# ---------------- Mario height (copied logic of pipe3/mario_y.py, camera from camera()) ---------------------------------
def pipes(p):
    blk = p[62:71].astype(np.int16)
    nonsky = np.abs(blk - SKY) > 2
    uniform = (blk.max(0) - blk.min(0)) <= 3
    body = nonsky.all(0) & uniform
    out = []
    c = 0
    while c < 84:
        if body[c]:
            c0 = c
            while c < 84 and (body[c] or (c + 1 < 84 and body[c + 1])):
                c += 1
            c1 = c - 1
            if c1 - c0 + 1 >= 6 or (c0 == 0 and c1 - c0 + 1 >= 2) or (c1 == 83 and c1 - c0 + 1 >= 2):
                tops = []
                for cc in range(c0, c1 + 1):
                    rr = 62
                    while rr > 20 and abs(int(p[rr - 1, cc]) - SKY) > 2:
                        rr -= 1
                    tops.append(rr)
                r = int(np.floor(np.median(tops)))
                lr = min(r + 2, 71)
                l0 = c0
                while l0 > 0 and l0 > c0 - 2 and abs(int(p[lr, l0 - 1]) - SKY) > 2:
                    l0 -= 1
                l1 = c1
                while l1 < 83 and l1 < c1 + 2 and abs(int(p[lr, l1 + 1]) - SKY) > 2:
                    l1 += 1
                out.append((l0, l1, r, c0, c1))
        else:
            c += 1
    return out


def mario_head(p, mc):
    pp = pipes(p)
    c0 = max(int(np.floor(mc)) - 1, 0)
    c1 = min(int(np.ceil(mc)) + 5, 83)
    if c0 > c1:
        return np.nan
    mask = p[28:73, c0:c1 + 1].astype(np.int16) < 128
    for (l0, l1, top, b0, b1) in pp:
        lo, hi = max(min(l0, b1 - 11) - 1, c0), min(max(l1, b0 + 11) + 1, c1)
        if lo <= hi:
            mask[max(top - 1 - 28, 0):max(top + 7 - 28, 0), lo - c0:hi - c0 + 1] = False
        lo, hi = max(b0 - 1, c0), min(b1 + 1, c1)
        if lo <= hi:
            mask[max(top + 7 - 28, 0):, lo - c0:hi - c0 + 1] = False
    rows = np.flatnonzero(mask.any(1))
    return rows[0] + 28 if len(rows) else np.nan


def heights(d, cam, xmin=380, xmax=1000):
    pic, x = d["picture"], d["x_before"]
    N = len(x)
    hgt = np.full(N, np.nan)
    for i in np.flatnonzero((x >= xmin) & (x <= xmax)):
        mc = (x[i] - cam[i]) / COLPX
        hd = mario_head(pic[i], mc)
        hgt[i] = (72.8 - (hd + 5.6)) * ROWPX
    return hgt


def stack_scroll(d, cam):
    """camera displacement between the oldest and the newest picture of each 4-picture stack (px)."""
    idx = d["idx"]
    return cam - cam[idx[:, 0]]
