"""Shared helpers for the late-zones analysis (offline only; no game play)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace, load_weights, stack_index, run_forward, cached_features  # noqa: E402,F401

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]

TARGETS = {
    "pipe4": [15, 20, 21, 28],
    "x1232": [9, 11, 12, 24],
    "pit2": [4, 8, 26],
    "x1513": [3, 10],
}


def exact_hidden(call, wpath=None, cache=True):
    """Exact float32 hidden + q for all rebuilt rows of a call, with the weights that played it (cached here)."""
    f = HERE / f"hidden_exact_{int(call):03d}.npz"
    if cache and f.is_file() and wpath is None:
        z = np.load(f)
        return z["rows"], z["h"], z["q"]
    t, _ = load_trace(call)
    if wpath is None:
        wpath = ROOT / "log" / "calls" / f"{int(call):03d}" / "weights.npz"
    w = load_weights(wpath)
    rows, q, h = run_forward(w, t)
    if cache and wpath == ROOT / "log" / "calls" / f"{int(call):03d}" / "weights.npz":
        np.savez(f, rows=rows, h=h.astype(np.float32), q=q.astype(np.float32))
    return rows, h, q


def ep_rows(t, e):
    return np.flatnonzero(t["episode"] == e)
