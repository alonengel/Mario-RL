"""Shared helpers for the late-left area (offline only; never plays).

load(call) -> dict with
  res, tr          result.json and trace arrays of log/calls/CALL
  z                state table (work/analysis/state/state_CALL.npz), one entry per trace row
  rows             valid trace rows (4 recorded pictures), index into the trace
  pre, q2          step-2 (work/try2.npz) pre-activations (n,512) and Q (n,12) for those rows (cache_CCC.npz)
  pos              trace row -> index into rows (or -1)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from util import load_call, NAMES, load_weights  # noqa: E402,F401

LEFT = [6, 7, 8, 9]
NONLEFT = [0, 1, 2, 3, 4, 5, 10, 11]
A_ACT = [2, 4, 5, 7, 9]
HOLDS_A = np.isin(np.arange(12), A_ACT)
IS_LEFT = np.isin(np.arange(12), LEFT)

# level zones (level x of Mario, screen px). Pipes: 1 at 448, 2 at 608-639, 3 at 736-767 (blocks at 722),
# 4 at 912-943 (blocks at 898). Pit 1 [1104,1136), block group 1232-1279, high row 1280-1407, pit 2 [1376,1424).
ZONES = [("start", 0, 200), ("G1", 200, 340), ("pipe1-2", 340, 600), ("p2top", 600, 640), ("gap2-3", 640, 736),
         ("gap3-4", 736, 898), ("p4", 898, 950), ("pit1", 950, 1140), ("block", 1140, 1290), ("pit2", 1290, 1440),
         ("gpair", 1440, 1560), ("far", 1560, 5000)]
ZNAMES = [z[0] for z in ZONES]


def zone_of(x):
    x = np.asarray(x)
    out = np.full(x.shape, -1, dtype=np.int64)
    for i, (_, lo, hi) in enumerate(ZONES):
        out[(x >= lo) & (x < hi)] = i
    return out


def load(call):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    c = np.load(HERE / f"cache_{call:03d}.npz")
    rows, pre, q2 = c["rows"], c["pre"], c["q2"]
    pos = np.full(len(tr["episode"]), -1, dtype=np.int64)
    pos[rows] = np.arange(len(rows))
    return dict(call=call, res=res, tr=tr, z=z, rows=rows, pre=pre, q2=q2, pos=pos)


def left_lead(q):
    """best left Q minus best non-left Q (positive = greedy action is a left action)."""
    q = np.asarray(q)
    return q[..., LEFT].max(-1) - q[..., NONLEFT].max(-1)


def ground_state(z, i):
    """'G' on ground, 'A' airborne, '?' unknown (Mario not found)."""
    if z["on_ground"][i]:
        return "G"
    if z["airborne"][i]:
        return "A"
    return "?"


def try2():
    return load_weights(ROOT / "work" / "try2.npz")


def unit_hidden(pre, unit_rows, biases):
    """relu(pre[:, u] + extra) for thresholded copies: unit_rows = list of source units, biases = list of -T."""
    return np.maximum(pre[:, unit_rows] + np.asarray(biases)[None, :], 0.0)
