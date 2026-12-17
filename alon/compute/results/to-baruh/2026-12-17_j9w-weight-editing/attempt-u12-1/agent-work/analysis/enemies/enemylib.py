"""Shared helpers: panorama background, detected objects, enemy erasing (input ablation)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
sys.path.insert(0, str(HERE.parent / "state"))
from camlib import Panorama, R0  # noqa: E402

S = 256 / 84


def load_pano():
    d = dict(np.load(HERE / "pano_000.npz"))
    p = Panorama(d["g"].shape[1] - 2)
    p.g, p.ph, p.phw, p.g_unst, p.ph_unst = d["g"], d["ph"], d["phw"], d["g_unst"], d["ph_unst"]
    return p


def load_objs():
    o = dict(np.load(HERE / "enemies_000.npz"))
    by_row = {}
    for j, r in enumerate(o["row"]):
        by_row.setdefault(int(r), []).append(j)
    return o, by_row


def ground_enemies(o, by_row, i, xb, lo=-40, hi=140, min_bottom=66):
    """objects in row i whose bottom row >= min_bottom (ground level), left edge relative to Mario's x in [lo, hi]."""
    out = []
    for j in by_row.get(int(i), []):
        rel = o["lx"][j] - xb
        if o["bottom"][j] >= min_bottom and lo <= rel <= hi:
            out.append((float(rel), j))
    return sorted(out)


def erase(pic_row, i, z, o, by_row, pano, bgcache, min_bottom=40, max_bottom=73):
    """copy of picture i with the detected objects (bottom row in [min_bottom, max_bottom]) painted with the
    static background. Mario's box is never touched. Returns (new picture, number of pixels changed)."""
    p = pic_row.copy()
    c = int(z["camera_x"][i])
    if c not in bgcache:
        bgcache[c] = pano.background(c)
    bg, exact, unst = bgcache[c]
    full = np.full((84, 84), np.nan)
    full[R0:] = bg
    keep = np.zeros((84, 84), bool)
    if z["found"][i]:
        mc = z["mario_col"][i]
        t, b = z["mario_row_top"][i], z["mario_row_bottom"][i]
        keep[max(t - 2, 0):b + 3, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = True
    else:
        mc = z["mario_col_pred"][i]
        keep[:, max(int(np.floor(mc - 3)), 0):int(np.ceil(mc + 3)) + 1] = True
    changed = 0
    for j in by_row.get(int(i), []):
        if not (min_bottom <= o["bottom"][j] <= max_bottom):
            continue
        l, r = int(o["lcol"][j]), int(o["rcol"][j])
        if r - l + 1 < 6:
            mid = (l + r) / 2
            l, r = int(np.floor(mid - 2.5)), int(np.ceil(mid + 2.5))
        l, r = max(l - 1, 0), min(r + 1, 83)
        b = int(o["bottom"][j])
        t = min(int(o["top"][j]), b - 6)
        t = max(t - 1, R0)
        b = min(b + 1, 73)
        box = np.zeros((84, 84), bool)
        box[t:b + 1, l:r + 1] = True
        diff = np.abs(p.astype(np.float64) - np.nan_to_num(full, nan=p.astype(np.float64)))
        sel = box & ~keep & (diff > 4) & ~np.isnan(full)
        p[sel] = np.clip(np.round(full[sel]), 0, 255).astype(np.uint8)
        changed += int(sel.sum())
    return p, changed
