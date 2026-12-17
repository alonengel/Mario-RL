"""Shared helpers for the pipe3-units analysis (read-only use of the project data).
All outputs go to work/agents2/pipe3-units/."""
import sys

sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ME = Path(__file__).resolve().parent
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
NETS = {0: ROOT / "base.npz", 1: ROOT / "log" / "steps" / "01" / "network.npz",
        2: ROOT / "log" / "steps" / "02" / "network.npz"}


def load_net(path):
    with np.load(path) as z:
        return {k: z[k].copy() for k in z.files}


def load_call(c, feat=True):
    t = np.load(ROOT / "log" / "calls" / f"{c:03d}" / "trace.npz")
    d = {k: t[k] for k in t.files}
    if feat:
        f = np.load(ROOT / "work" / "cache" / f"feat{c:03d}.npz")
        d["feat"] = f["feat"].astype(np.float32)
        d["exact"] = f["exact"]
        d["idx"] = f["idx"]
    return d


def pre(w, feat):
    return feat @ w["7.weight"].T + w["7.bias"]


def qfrom(w, z):
    return np.maximum(z, 0) @ w["9.weight"].T + w["9.bias"]


def prev_action(d):
    """Action executed at the previous decision of the same episode (-1 at the first recorded decision)."""
    ep, a = d["episode"], d["action"]
    p = np.full(len(a), -1)
    same = np.r_[False, ep[1:] == ep[:-1]]
    p[1:][same[1:]] = a[:-1][same[1:]]
    return p
