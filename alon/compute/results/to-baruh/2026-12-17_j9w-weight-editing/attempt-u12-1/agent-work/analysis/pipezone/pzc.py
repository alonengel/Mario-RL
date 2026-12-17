"""Shared helpers for the pipe-zone analysis (offline only; never plays, never runs mario_tool.py as a program).

- load(call): result dict, trace dict, state dict (state_CALL.npz)
- W_BASE(), W_TRY1(): weight dicts
- variants(): dict of named weight sets: base, try1, E1only (base+E1), C1only (base+C1)
- qh_rows(w, tr, rows): exact forward() Q and hidden for trace rows (needs all 4 pictures recorded)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))
from util import load_call, base, obs_for, qh, features, valid_rows, stack_index, write_png, montage, NAMES, load_weights  # noqa

A_ACTS = np.array([2, 4, 5, 7, 9])
NONA_ACTS = np.array([0, 1, 3, 6, 8, 10, 11])
HOLDS_A = np.zeros(12, bool)
HOLDS_A[A_ACTS] = True
HOLDS_R = np.zeros(12, bool)
HOLDS_R[[1, 2, 3, 4]] = True
HOLDS_L = np.zeros(12, bool)
HOLDS_L[[6, 7, 8, 9]] = True
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
PIPES = [("p1", 448, 434, 2), ("p2", 608, 594, 3), ("p3", 736, 722, 4), ("p4", 912, 898, 4)]


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


def W_BASE():
    return base()


def W_TRY1():
    return load_weights(ROOT / "work" / "try1.npz")


def variants():
    b = base()
    t = W_TRY1()
    e1 = {k: v.copy() for k, v in b.items()}
    e1["9.weight"][2, 367] = t["9.weight"][2, 367]
    c1 = {k: v.copy() for k, v in b.items()}
    c1["7.weight"][0, :] = t["7.weight"][0, :]
    c1["7.bias"][0] = t["7.bias"][0]
    c1["9.weight"][:, 0] = t["9.weight"][:, 0]
    return {"base": b, "try1": t, "E1only": e1, "C1only": c1}


def qh_rows(w, tr, rows):
    obs = obs_for(tr, np.asarray(rows))
    return qh(w, obs)


def apref(q):
    q = np.atleast_2d(q)
    return q[:, HOLDS_A].max(1) - q[:, ~HOLDS_A].max(1)


def top3(q):
    o = np.argsort(-q)
    return " ".join(f"{SHORT[a]}={q[a]:.2f}" for a in o[:3])


def ep_rows(tr, e):
    return np.flatnonzero(tr["episode"] == e)


def stretch(im):
    im = im.astype(np.float32)
    lo_, hi_ = np.percentile(im, 1), np.percentile(im, 99.5)
    return np.clip((im - lo_) / max(hi_ - lo_, 1) * 255, 0, 255).astype(np.uint8)
