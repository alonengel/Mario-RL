"""Shared helpers for the first-goomba analysis (no game play; only recorded data + forward of Linear 7/9)."""
import sys

sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace, load_weights, stack_index, cached_features  # noqa: E402

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
SHORT = ["no", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
DEATHS = [0, 7, 8, 11, 16, 27, 29]


def load_all():
    t, res = load_trace(0)
    w = load_weights(ROOT / "base.npz")
    return t, res, w


def ep_rows(t, e):
    return np.flatnonzero(t["episode"] == e)
