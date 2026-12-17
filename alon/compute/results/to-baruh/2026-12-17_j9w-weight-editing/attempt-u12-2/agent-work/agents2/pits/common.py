"""Shared helpers for the pits analysis (read-only access to traces, caches and networks)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
RIGHT = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
LEFT = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], bool)
CALL_FILES = {0: "000", 1: "001", 2: "002"}
NET_FILES = {"base": ROOT / "base.npz", "s1": ROOT / "log" / "steps" / "01" / "network.npz",
             "s2": ROOT / "log" / "steps" / "02" / "network.npz"}
CALL_NET = {0: "base", 1: "s1", 2: "s2"}
PIT1 = (1104, 1136)
PIT2 = (1376, 1424)


def trace(call):
    return dict(np.load(ROOT / "log" / "calls" / CALL_FILES[call] / "trace.npz"))


def feats(call):
    c = np.load(ROOT / "work" / "cache" / ("feat" + CALL_FILES[call] + ".npz"))
    return c["feat"].astype(np.float32), c["exact"], c["idx"]


def net(name_or_path):
    p = NET_FILES.get(name_or_path, name_or_path)
    with np.load(p) as z:
        return {k: z[k].copy() for k in z.files}


def pre(w, f):
    return f @ w["7.weight"].T + w["7.bias"]


def qh(w, f):
    z = pre(w, f)
    h = np.maximum(z, 0)
    return h @ w["9.weight"].T + w["9.bias"], h, z
