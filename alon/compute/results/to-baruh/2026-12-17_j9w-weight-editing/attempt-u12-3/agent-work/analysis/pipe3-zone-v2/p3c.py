"""Shared helpers for the pipe3-zone-v2 analysis (offline; recorded data only; no game play, no fitting)."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # never write .pyc files into shared folders
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))
from common import NAMES, load_trace, load_weights, stack_index  # noqa: E402,F401
from png import montage, save_png, upscale  # noqa: E402,F401

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
HAS_L = np.array([a in (6, 7, 8, 9) for a in range(12)])
HAS_R = np.array([a in (1, 2, 3, 4) for a in range(12)])
HAS_B = np.array([a in (3, 4, 8, 9) for a in range(12)])
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
PX = 256 / 84.0

EPS_BASE = [0, 1, 13, 19, 23]
EPS_OPEN = [2, 14, 17, 22, 25, 27]
EPS_ALL = EPS_BASE + EPS_OPEN


def weights(call):
    if call == 0:
        return load_weights(ROOT / "base.npz")
    return load_weights(ROOT / "work" / "try1.npz")


def exact_hidden(call):
    """Exact float32 hidden + q for reconstructible rows (cached in this folder)."""
    path = HERE / f"hid_{call:03d}.npz"
    if path.is_file():
        z = np.load(path)
        return z["rows"], z["h"], z["q"]
    from common import run_forward
    t, _ = load_trace(call)
    w = weights(call)
    rows, q, h = run_forward(w, t)
    np.savez(path, rows=rows, h=h.astype(np.float32), q=q.astype(np.float32))
    return rows, h.astype(np.float32), q.astype(np.float32)


def ep_rows(t, e):
    return np.flatnonzero(t["episode"] == e)


def auc(a, b):
    """P(random element of a > random element of b) (ties count 1/2)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    allv = np.r_[a, b]
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
