"""Shared loaders for stuck-units analysis."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def load(with_feat=False):
    t = dict(np.load(ROOT / "log" / "calls" / "000" / "trace.npz"))
    w = dict(np.load(ROOT / "base.npz"))
    d = dict(t=t, w=w)
    d["H"] = t["hidden"].astype(np.float32)
    d["q"] = t["q"].astype(np.float32)
    d["x"] = t["x_before"].astype(np.int64)
    d["ep"] = t["episode"].astype(np.int64)
    d["step"] = t["step"].astype(np.int64)
    d["act"] = t["action"].astype(np.int64)
    d["rnd"] = t["random"].astype(bool)
    if with_feat:
        f = np.load(ROOT / "work" / "cache" / "feat000.npz")
        d["feat"] = f["feat"]
        d["exact"] = f["exact"]
        d["idx"] = f["idx"]
    return d


def qfrom(H, w9, b9):
    return H @ w9.T + b9
