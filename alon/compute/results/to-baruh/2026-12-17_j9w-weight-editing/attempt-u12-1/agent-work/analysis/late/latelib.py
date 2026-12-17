"""Shared helpers for the late-level analysis (x > 1000), calls 0 and 1. Offline only.

- load(call): result, trace, state table
- tiny 3x5 digit font: draw_text(img, r, c, text, val, scale)
- panorama for the late level from both calls (camlib.Panorama), cached in pano_late.npz
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT / "work" / "analysis" / "state"))
from util import load_call, NAMES, write_png, montage, load_weights, qh, obs_for, valid_rows, stack_index  # noqa: E402,F401
from camlib import Panorama, R0, XJ, prev_index  # noqa: E402,F401

S = 256 / 84
SY = 240 / 84
A_ACT = [2, 4, 5, 7, 9]
NONA_ACT = [0, 1, 3, 6, 8, 10, 11]


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


FONT = {
    "0": ["111", "101", "101", "101", "111"], "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"], "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"], "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"], "7": ["111", "001", "010", "010", "010"],
    "8": ["111", "101", "111", "101", "111"], "9": ["111", "101", "111", "001", "111"],
    "-": ["000", "000", "111", "000", "000"], "+": ["000", "010", "111", "010", "000"],
    " ": ["000", "000", "000", "000", "000"], ".": ["000", "000", "000", "000", "010"],
    "A": ["010", "101", "111", "101", "101"], "B": ["110", "101", "110", "101", "110"],
    "R": ["110", "101", "110", "101", "101"], "L": ["100", "100", "100", "100", "111"],
    "N": ["101", "111", "111", "111", "101"], "U": ["101", "101", "101", "101", "111"],
    "D": ["110", "101", "101", "101", "110"], "x": ["000", "101", "010", "101", "000"],
    "s": ["011", "100", "010", "001", "110"], "*": ["000", "101", "010", "101", "000"],
    "G": ["111", "100", "101", "101", "111"], "^": ["010", "101", "000", "000", "000"],
    "v": ["000", "000", "101", "101", "010"], "q": ["111", "101", "111", "001", "001"],
    "a": ["000", "111", "011", "101", "111"], "P": ["110", "101", "110", "100", "100"],
    "h": ["100", "100", "111", "101", "101"], "r": ["000", "110", "100", "100", "100"],
    "/": ["001", "001", "010", "100", "100"], "=": ["000", "111", "000", "111", "000"],
    "E": ["111", "100", "110", "100", "111"], "o": ["000", "111", "101", "101", "111"],
}


def draw_text(img, r, c, text, val=255, scale=1):
    for k, ch in enumerate(text):
        g = FONT.get(ch, FONT[" "])
        for i in range(5):
            for j in range(3):
                if g[i][j] == "1":
                    rr, cc = r + i * scale, c + (k * 4 + j) * scale
                    img[rr:rr + scale, cc:cc + scale] = val
    return img


def short(a):
    return {0: "N", 1: "R", 2: "RA", 3: "RB", 4: "RAB", 5: "A", 6: "L", 7: "LA", 8: "LB", 9: "LAB", 10: "D", 11: "U"}[int(a)]


def late_panorama(cam_min=850, rebuild=False):
    """Panorama (generic g at screen-px resolution, rows R0..83) built from both calls' pictures with camera >= cam_min.
    Mario's level-x window (previous..current x, -10..+26) is never accumulated."""
    f = HERE / "pano_late.npz"
    if f.exists() and not rebuild:
        d = dict(np.load(f))
        p = Panorama(d["g"].shape[1] - 2)
        p.g, p.ph, p.phw, p.g_unst, p.ph_unst = d["g"], d["ph"], d["phw"], d["g_unst"], d["ph_unst"]
        return p
    pics, cams, lo, hi = [], [], [], []
    for call in (0, 1):
        res, tr, z = load(call)
        cam = z["camera_x"].astype(np.int64)
        xb = tr["x_before"].astype(np.int64)
        prev = prev_index(tr["episode"], tr["step"])
        xp = np.where(prev >= 0, xb[np.maximum(prev, 0)], xb)
        m = np.flatnonzero(cam >= cam_min)
        pics.append(tr["picture"][m])
        cams.append(cam[m])
        lo.append(np.minimum(xb, xp)[m] - 10)
        hi.append(np.maximum(xb, xp)[m] + 26)
    pic = np.concatenate(pics)
    cam = np.concatenate(cams)
    excl = (np.concatenate(lo), np.concatenate(hi))
    p = Panorama(int(cam.max() + 300)).build(pic, cam, excl, np.arange(len(cam)))
    np.savez_compressed(f, g=p.g, ph=p.ph, phw=p.phw, g_unst=p.g_unst, ph_unst=p.ph_unst)
    return p
