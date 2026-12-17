"""Shared helpers for the pits analysis (offline only, never plays).

Pit geometry (level x of the gap in the ground; established from pictures in geometry.py):
  PIT1 = (1104, 1136)   ground ends at 1103, resumes at 1136 (2 blocks)
  PIT2 = (1376, 1424)   ground ends at 1375, resumes at 1424 (3 blocks)
These are overwritten by the measured values if geometry.py has been run (pit_geometry.json).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from util import load_call, base, obs_for, qh, features, valid_rows, stack_index, write_png, montage, NAMES, load_weights  # noqa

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

PIT1 = (1104, 1136)
PIT2 = (1376, 1424)
_g = HERE / "pit_geometry.json"
if _g.exists():
    _d = json.loads(_g.read_text())
    PIT1 = tuple(_d["pit1"])
    PIT2 = tuple(_d["pit2"])

TRY1 = ROOT / "work" / "try1.npz"


def state(call):
    return dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))


def load(call):
    res, tr = load_call(call)
    z = state(call)
    return res, tr, z


def apref(q):
    q = np.asarray(q)
    return q[..., HOLDS_A].max(-1) - q[..., ~HOLDS_A].max(-1)


def topk(q, k=3):
    o = np.argsort(-q)
    return " ".join(f"{SHORT[a]}={q[a]:.2f}" for a in o[:k])


def gap(q):
    s = np.sort(q)[::-1]
    return s[0] - s[1]
