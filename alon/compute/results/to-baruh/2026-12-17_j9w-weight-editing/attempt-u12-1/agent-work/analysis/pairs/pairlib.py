"""Shared helpers for the Goomba-pair analysis (area work/analysis/pairs). Offline only; never plays.

- load(call): result, trace, state table
- short(a): action short name
- ground_dark_runs(pic, cam): dark (grey < 60) column runs in the ground band rows 62-72 (Goomba feet / eyes),
  as (level x left, level x right, row top, row bottom)
- weights: base(), step2() (= work/try2.npz)
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT / "work" / "analysis" / "late"))
from util import load_call, NAMES, write_png, montage, load_weights, qh, obs_for, valid_rows, stack_index, features  # noqa
from latelib import draw_text  # noqa: E402

S = 256 / 84      # screen px per picture column
SY = 240 / 84     # screen px per picture row
A_ACT = [2, 4, 5, 7, 9]
NONA_ACT = [0, 1, 3, 6, 8, 10, 11]
L_ACT = [6, 7, 8, 9]
SHORT = {0: "N", 1: "R", 2: "RA", 3: "RB", 4: "RAB", 5: "A", 6: "L", 7: "LA", 8: "LB", 9: "LAB", 10: "D", 11: "U"}


def short(a):
    return SHORT[int(a)]


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


def step2():
    return load_weights(ROOT / "work" / "try2.npz")


def base():
    return load_weights(ROOT / "base.npz")


def col_to_x(cam, col):
    """level x of the centre of picture column col."""
    return cam + (col + 0.5) * S - 0.5


def ground_dark_runs(pic, cam, r0=62, r1=73, thr=60):
    band = pic[r0:r1]
    dark = (band < thr).any(0)
    runs, j = [], 0
    while j < 84:
        if dark[j]:
            k = j
            while k + 1 < 84 and dark[k + 1]:
                k += 1
            rr = np.flatnonzero((band[:, j:k + 1] < thr).any(1)) + r0
            runs.append((cam + j * S, cam + (k + 1) * S, int(rr.min()), int(rr.max())))
            j = k + 1
        else:
            j += 1
    return runs


def a_pref(q):
    q = np.asarray(q)
    return q[..., A_ACT].max(-1) - q[..., NONA_ACT].max(-1)
