"""Shared helpers for the Koopa / x-1800 pair analysis (area work/analysis/koopa). Offline only; never plays.

- load(call): result, trace, state table
- cache(call): exact step-4 cache (ko01_cache.py): rows, pre (n,512), q4 (n,12), far_rows, far_feat
- short(a), A_ACT, NONA_ACT, L_ACT, a_pref(q)
- objects_in (far/f05_objects.py: residual blobs against the far panorama) and goombas (pairs/goomba.py)
- koopa_goombas(tr, z, i): Koopa interval and ground-Goomba centres for trace row i (far level only)
No bytecode is written anywhere (sys.dont_write_bytecode), so importing other areas' modules creates no files.
"""
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT / "work" / "analysis" / "far"))
sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from util import load_call, NAMES, write_png, montage, load_weights, qh, obs_for, valid_rows, stack_index, features  # noqa
from f05_objects import objects_in  # noqa: E402
from goomba import goombas  # noqa: E402

A_ACT = [2, 4, 5, 7, 9]
NONA_ACT = [0, 1, 3, 6, 8, 10, 11]
L_ACT = [6, 7, 8, 9]
SHORT = {0: "N", 1: "R", 2: "RA", 3: "RB", 4: "RAB", 5: "A", 6: "L", 7: "LA", 8: "LB", 9: "LAB", 10: "D", 11: "U"}
HA = np.isin(np.arange(12), A_ACT)
HL = np.isin(np.arange(12), L_ACT)
ZONES = [("START", 0, 200), ("G1", 200, 330), ("RUN1", 330, 560), ("P2", 560, 640), ("GAP23", 640, 714),
         ("P3", 714, 770), ("GAP34", 770, 880), ("P4", 880, 944), ("PIT1RUN", 944, 1104), ("PIT1", 1104, 1136),
         ("MID", 1136, 1290), ("PIT2RUN", 1290, 1376), ("PIT2", 1376, 1424), ("PAIR", 1424, 1560),
         ("KOOPA", 1560, 1700), ("QBLK", 1700, 1800), ("FAR", 1800, 99999)]
CALLS = range(6)


def zone_of(x):
    for n, a, b in ZONES:
        if a <= x < b:
            return n
    return "?"


def short(a):
    return SHORT[int(a)]


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


def cache(call):
    return dict(np.load(HERE / f"cache4_{call:03d}.npz"))


def step4():
    return load_weights(ROOT / "work" / "try4.npz")


def a_pref(q):
    q = np.asarray(q)
    return q[..., A_ACT].max(-1) - q[..., NONA_ACT].max(-1)


def tag(z, i):
    if z["on_ground"][i]:
        g = "G"
    elif z["ascending"][i]:
        g = "^"
    elif z["descending"][i]:
        g = "v"
    else:
        g = "-"
    return g + ("CJ" if z["can_jump"][i] else "  ")


def koopa_goombas(tr, z, i, thr=18):
    """Koopa (left, right level x) or None, list of ground-Goomba centres (level x) from both detectors."""
    cam = int(z["camera_x"][i])
    obs = objects_in(tr["picture"][i], cam, z, i, thr)
    kx = [(a, b) for a, b, r0, r1, n, sg in obs if r0 <= 66 and r1 >= 70 and n >= 6 and 1550 <= a <= 1760]
    blobs = [0.5 * (a + b) for a, b, r0, r1, n, sg in obs if r0 >= 67 and r1 >= 70 and n >= 6 and a > 1740]
    col = z["mario_col"][i] if np.isfinite(z["mario_col"][i]) else z["mario_col_pred"][i]
    gs = [g[0] for g in goombas(tr["picture"][i], cam, col) if g[0] > 1700]
    return (kx[0] if kx else None), blobs, gs


def lin(w, F):
    """exact float64 Linear 7 / 9 from conv features F: Q, hidden, pre."""
    pre = F @ w["7.weight"].T.astype(np.float64) + w["7.bias"].astype(np.float64)
    h = np.maximum(pre, 0)
    return h @ w["9.weight"].T.astype(np.float64) + w["9.bias"].astype(np.float64), h, pre
