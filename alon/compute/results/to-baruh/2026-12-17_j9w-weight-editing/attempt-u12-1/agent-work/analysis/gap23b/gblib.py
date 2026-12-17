"""Shared helpers for the gap-2-3 re-examination (area work/analysis/gap23b). Offline only: never plays, never runs
mario_tool.py as a program (forward() is used through work/scripts/util.qh).

- load(call): result dict, trace dict, state dict (work/analysis/state/state_CALL.npz)
- W4(): the step-4 network (work/try4.npz); W(path)
- cache(call): step-4 pre-activations (all 512 units) and Q on every valid row (gb02_cache.py writes cache4_CALL.npz)
- geometry of the pipe zone (gap23 report): pipe 2 left edge 608 (blocking x 594, 48 px high, top x 596-639 standing),
  pipe 3 left edge 736 (blocking x 722, 64 px high). Gap floor x 640-736.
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

CALLS = (0, 1, 2, 3, 4, 5)
CALL_NET = {0: "base.npz", 1: "work/try1.npz", 2: "work/try2.npz", 3: "work/try3a.npz", 4: "work/try3.npz",
            5: "work/try4.npz"}
SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
HL = np.isin(np.arange(12), [6, 7, 8, 9])
HB = np.isin(np.arange(12), [3, 4, 8, 9])
HR = np.isin(np.arange(12), [1, 2, 3, 4])
PROTECTED = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"]
P2_LEFT, P2_BLOCK, P2_RIGHT = 608, 594, 640
P3_LEFT, P3_BLOCK = 736, 722
ZONES = [(0, 200, "start"), (200, 420, "G1"), (420, 586, "p1-p2"), (586, 641, "p2"), (641, 736, "gap23"),
         (736, 900, "p3-p4"), (900, 1150, "pit1"), (1150, 1300, "blocks"), (1300, 1450, "pit2"), (1450, 99999, "late")]
ZN = [z[2] for z in ZONES]


def zone_idx(x):
    x = np.asarray(x)
    out = np.zeros(x.shape, dtype=np.int64)
    for i, (lo, hi, _) in enumerate(ZONES):
        out[(x >= lo) & (x < hi)] = i
    return out


def zone(x):
    return ZN[int(zone_idx(np.array([x]))[0])]


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    return res, tr, z


def W(path):
    return load_weights(ROOT / path)


def W4():
    return load_weights(ROOT / "work" / "try4.npz")


def cache(call):
    """rows (valid trace rows), pre (n, 512) float32 step-4 pre-activations, q (n, 12) step-4 Q."""
    return dict(np.load(HERE / f"cache4_{call:03d}.npz"))


def apref(q):
    q = np.atleast_2d(q)
    return q[:, HA].max(1) - q[:, ~HA].max(1)


def top3(q):
    o = np.argsort(-q)
    return " ".join(f"{SHORT[a]}={q[a]:.2f}" for a in o[:3])


def vstate(z, i):
    if z["on_ground"][i]:
        return "G"
    if z["ascending"][i]:
        return "^"
    if z["descending"][i]:
        return "v"
    return "-"


def check_protected(w, b):
    return all(np.array_equal(w[k], b[k]) for k in PROTECTED)


def copy_unit(w, dst, src, threshold, pushes):
    """thresholded copy: h_dst = relu(pre_src - threshold), new 9.weight column with the given pushes (others 0)."""
    w["7.weight"][dst, :] = w["7.weight"][src, :]
    w["7.bias"][dst] = w["7.bias"][src] - np.float32(threshold)
    w["9.weight"][:, dst] = 0.0
    for a, v in pushes.items():
        w["9.weight"][a, dst] = np.float32(v)
