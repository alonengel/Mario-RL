"""Shared helpers for the gap-2-3 analysis (pipes 2 and 3, x ~ 520-760). Offline only: never plays, never runs
mario_tool.py as a program (forward() is used through work/scripts/util.qh).

- load(call): result dict, trace dict, state dict (work/analysis/state/state_CALL.npz)
- weights: W_BASE(), W_TRY1(), W_TRY2(), W_TRY3A()
- geometry: pipe 2 left edge 608 (blocking x 594, top 3 blocks = 48 px high, top surface x 608-640, Mario stands on it
  for x ~ 596-639), pipe 3 left edge 736 (blocking x 722, 4 blocks = 64 px high). Gap between them: level x 640-736.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT / "work" / "analysis" / "state"))
sys.path.insert(0, str(ROOT))
from util import load_call, base, obs_for, qh, features, valid_rows, stack_index, write_png, montage, NAMES, load_weights  # noqa: E402,F401
from camlib import Panorama, R0, XJ, prev_index  # noqa: E402,F401

S = 256 / 84
SY = 240 / 84
A_ACTS = np.array([2, 4, 5, 7, 9])
HOLDS_A = np.zeros(12, bool)
HOLDS_A[A_ACTS] = True
HOLDS_L = np.zeros(12, bool)
HOLDS_L[[6, 7, 8, 9]] = True
HOLDS_R = np.zeros(12, bool)
HOLDS_R[[1, 2, 3, 4]] = True
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
P2_LEFT, P2_BLOCK, P2_RIGHT = 608, 594, 640
P3_LEFT, P3_BLOCK = 736, 722


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


def W_BASE():
    return base()


def W_TRY1():
    return load_weights(ROOT / "work" / "try1.npz")


def W_TRY2():
    return load_weights(ROOT / "work" / "try2.npz")


def W_TRY3A():
    return load_weights(ROOT / "work" / "try3a.npz")


def apref(q):
    q = np.atleast_2d(q)
    return q[:, HOLDS_A].max(1) - q[:, ~HOLDS_A].max(1)


def top3(q):
    o = np.argsort(-q)
    return " ".join(f"{SHORT[a]}={q[a]:.2f}" for a in o[:3])


def vstate(z, i):
    """one-letter vertical state from the state table: G ground, ^ rising, v falling, - apex/unknown"""
    if z["on_ground"][i]:
        return "G"
    if z["ascending"][i]:
        return "^"
    if z["descending"][i]:
        return "v"
    return "-"
