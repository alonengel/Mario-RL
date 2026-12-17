"""Shared helpers for the pit-1 analysis (offline only; never plays, never imports mario_tool to play).

Pit 1 = gap [1104, 1136) in level x; last standing x 1100 (pits/REPORT.md, pit_geometry.json).
d = 1100 - x (distance of Mario's x to the last standing x).
Pipe 4 occupies x 912-943 (top row 50); blocking x 898. Ground resumes at 944.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from util import load_call, base, obs_for, qh, features, valid_rows, stack_index, write_png, montage, NAMES, load_weights  # noqa

PIT1 = (1104, 1136)
LAST1 = 1100
PIT2 = (1376, 1424)
A_ACTS = np.array([2, 4, 5, 7, 9])
HOLDS_A = np.zeros(12, bool)
HOLDS_A[A_ACTS] = True
HOLDS_R = np.zeros(12, bool)
HOLDS_R[[1, 2, 3, 4]] = True
HOLDS_L = np.zeros(12, bool)
HOLDS_L[[6, 7, 8, 9]] = True
HOLDS_B = np.zeros(12, bool)
HOLDS_B[[3, 4, 8, 9]] = True
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
TRY3 = ROOT / "work" / "try3.npz"
CALLS = (0, 1, 2, 3, 4)
NETS = {0: "base.npz", 1: "work/try1.npz", 2: "work/try2.npz", 3: "work/try3a.npz", 4: "work/try3.npz"}


def state(call):
    return dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))


def load(call):
    res, tr = load_call(call)
    return res, tr, state(call)


def apref(q):
    q = np.asarray(q)
    return q[..., HOLDS_A].max(-1) - q[..., ~HOLDS_A].max(-1)


def topk(q, k=3):
    o = np.argsort(-q)
    return " ".join(f"{SHORT[a]}={q[a]:.2f}" for a in o[:k])


def gap(q):
    s = np.sort(q)[::-1]
    return s[0] - s[1]


def cache(call):
    """Exact step-3 Q, hidden and pre-activations for every valid row of a call (see p02_cache.py)."""
    return dict(np.load(HERE / f"cache3_{call:03d}.npz"))
