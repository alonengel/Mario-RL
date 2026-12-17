"""Shared loading helpers for late-failures analysis (call 000)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
HAS_R = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
HAS_L = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], bool)


def load(feat=False):
    t = dict(np.load(ROOT / "log" / "calls" / "000" / "trace.npz"))
    w = dict(np.load(ROOT / "base.npz"))
    d = dict(ep=t["episode"], step=t["step"], x=t["x_before"].astype(np.int64), q=t["q"], act=t["action"],
             rnd=t["random"], H=t["hidden"].astype(np.float32), pic=t["picture"], w=w)
    N = len(d["ep"])
    # dx to next decision within the same episode (0 at the last)
    nxt = np.r_[d["x"][1:], d["x"][-1]]
    same = np.r_[d["ep"][1:] == d["ep"][:-1], False]
    d["dx"] = np.where(same, nxt - d["x"], 0)
    # previous action within episode (-1 at first recorded decision)
    prev = np.r_[-1, d["act"][:-1]]
    first = np.r_[True, d["ep"][1:] != d["ep"][:-1]]
    d["prev"] = np.where(first, -1, prev)
    # running max x within episode (before decision)
    rmax = np.zeros(N, np.int64)
    for e in np.unique(d["ep"]):
        m = np.flatnonzero(d["ep"] == e)
        rmax[m] = np.maximum.accumulate(d["x"][m])
    d["rmax"] = rmax
    if feat:
        f = np.load(ROOT / "work" / "cache" / "feat000.npz")
        d["feat"] = f["feat"]
        d["exact"] = f["exact"]
    return d


def qfrom(H, w, W9=None, b9=None):
    W9 = w["9.weight"] if W9 is None else W9
    b9 = w["9.bias"] if b9 is None else b9
    return H @ W9.T + b9


def hidden_from(feat, W7, b7, chunk=2048):
    out = np.zeros((feat.shape[0], W7.shape[0]), np.float32)
    for s in range(0, feat.shape[0], chunk):
        out[s:s + chunk] = np.maximum(feat[s:s + chunk].astype(np.float32) @ W7.T + b7, 0)
    return out
