"""Shared helpers for the pipes analysis (offline only, never plays)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from util import load_call, base, obs_for, qh, features, valid_rows, stack_index, write_png, montage, NAMES  # noqa

A_ACTS = np.array([2, 4, 5, 7, 9])
NONA_ACTS = np.array([0, 1, 3, 6, 8, 10, 11])
HOLDS_A = np.zeros(12, bool)
HOLDS_A[A_ACTS] = True
HOLDS_R = np.zeros(12, bool)
HOLDS_R[[1, 2, 3, 4]] = True
HOLDS_L = np.zeros(12, bool)
HOLDS_L[[6, 7, 8, 9]] = True
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]

# pipes: (name, left edge x of the pipe in level px, x where small Mario is blocked at its base, height in blocks)
PIPES = [("p1", 448, 434, 2), ("p2", 608, 594, 3), ("p3", 736, 722, 4), ("p4", 912, 898, 4)]


def state(call=0):
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return z


def load(call=0):
    res, tr = load_call(call)
    z = state(call)
    return res, tr, z
