"""Synthesis-2 helpers (offline only: no game play, no fitting, no weight search).

load(call) -> dict for the rebuilt rows of call 0 or 1 with exact float32 hidden (Linear 7 is identical in base and try1),
the recorded actions, previous action / A state, phase labels (call 0: jump-phase; call 1: landing-detector's port),
Mario screen x m, feet row, zone names, and the try1 reference Q / argmax.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))
from common import NAMES, load_trace, load_weights, stack_index  # noqa: E402

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
SHORT = ["NO", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "DN", "UP"]
PIPES = np.array([594, 722, 898])
ZONES = [(0, 200, "start"), (200, 350, "goomba1"), (350, 460, "pipe1"), (460, 600, "pipe2appr"),
         (600, 730, "p2-p3"), (730, 905, "p3-p4"), (905, 1140, "pit1"), (1140, 1280, "bricks"),
         (1280, 1440, "pit2"), (1440, 1600, "gpair"), (1600, 99999, "late")]
W_TRY1 = load_weights(ROOT / "work/try1.npz")
_cache = {}


def zone_of(x):
    for lo, hi, n in ZONES:
        if lo <= x < hi:
            return n
    return "?"


def load(call):
    if call in _cache:
        return _cache[call]
    t, res = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
        loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
    else:
        z = np.load(ROOT / "work/analysis/pipe3-zone-v2/hid_001.npz")
        lab = np.load(ROOT / "work/analysis/landing-detector/labels001.npz")
        loc = np.load(ROOT / "work/analysis/landing-detector/loc001.npz")
    rows = z["rows"]
    h = z["h"].astype(np.float64)
    ep_full = t["episode"].astype(int)
    act_full = t["action"].astype(int)
    n = len(ep_full)
    same_prev = np.r_[False, ep_full[1:] == ep_full[:-1]]
    prev = np.full(n, -1)
    prev[same_prev] = act_full[:-1][same_prev[1:]]
    _, _, pos = stack_index(t)
    W9 = W_TRY1["9.weight"].astype(np.float64)
    b9 = W_TRY1["9.bias"].astype(np.float64)
    q_ref = h @ W9.T + b9
    d = dict(call=call, t=t, res=res, rows=rows, h=h, q_ref=q_ref, a_ref=q_ref.argmax(1), qmax=q_ref.max(1),
             ep=ep_full[rows], pos=pos[rows], x=t["x_before"][rows].astype(int), act=act_full[rows],
             prev=prev[rows], rnd=t["random"][rows].astype(bool), qrec=t["q"][rows].astype(np.float64),
             ph=lab["phase"][rows], land=lab["land"][rows].astype(bool), m=loc["m"][rows].astype(int),
             feet=loc["y"][rows].astype(float))
    d["prevA"] = np.array([HAS_A[a] if a >= 0 else False for a in d["prev"]])
    d["reg"] = np.where(d["qmax"] <= 5, "LOW", np.where(d["qmax"] <= 50, "MID", "HIGH"))
    d["zone"] = np.array([zone_of(v) for v in d["x"]])
    d["atbase"] = (np.abs(d["x"][:, None] - PIPES[None]) <= 6).any(1)
    d["maxx"] = {r["episode"]: r["max_x"] for r in res["episodes"]}
    d["inv"] = {int(r): j for j, r in enumerate(rows)}
    _cache[call] = d
    return d


def find(d, ep, x=None, pos=None):
    """index (rebuilt-row space) of the row of episode ep at level x (and/or decision index pos)."""
    s = d["ep"] == ep
    if x is not None:
        s &= d["x"] == x
    if pos is not None:
        s &= d["pos"] == pos
    j = np.flatnonzero(s)
    assert len(j) >= 1, (d["call"], ep, x, pos)
    return int(j[0]) if len(j) == 1 else [int(v) for v in j]


def apply(edit, W=None):
    """edit = list of (array, index tuple, delta). Returns new float64 W9, b9 (on top of try1)."""
    W = W_TRY1 if W is None else W
    W9 = W["9.weight"].astype(np.float64).copy()
    b9 = W["9.bias"].astype(np.float64).copy()
    for arr, idx, dl in edit:
        if arr == "9.weight":
            W9[idx] += dl
        elif arr == "9.bias":
            b9[idx] += dl
        else:
            raise ValueError(arr)
    return W9, b9


def a_cons(prevA, o, n):
    if prevA and HAS_A[o] and not HAS_A[n]:
        return "release added"
    if prevA and not HAS_A[o] and HAS_A[n]:
        return "release removed"
    if not prevA and not HAS_A[o] and HAS_A[n]:
        return "press added"
    if not prevA and HAS_A[o] and not HAS_A[n]:
        return "press removed"
    return "same A"
