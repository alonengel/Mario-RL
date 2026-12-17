"""Common helpers for the late-enemies analysis (read-only use of traces, caches and networks)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
RIGHT = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
LEFT = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], bool)

NETS = {0: ROOT / "base.npz", 1: ROOT / "log" / "steps" / "01" / "network.npz",
        2: ROOT / "log" / "steps" / "02" / "network.npz"}
CUR = NETS[2]


def load_net(p):
    with np.load(p) as z:
        return {k: z[k].copy() for k in z.files}


_cache = {}


def trace(call):
    if call not in _cache:
        t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
        c = np.load(ROOT / "work" / "cache" / f"feat{call:03d}.npz")
        t["feat"] = c["feat"].astype(np.float32)
        t["exact"] = c["exact"]
        t["idx"] = c["idx"]
        t["res"] = json.loads((ROOT / "log" / "calls" / f"{call:03d}" / "result.json").read_text())
        _cache[call] = t
    return _cache[call]


def preact(w, feat):
    return feat @ w["7.weight"].T + w["7.bias"]


def qh(w, feat):
    z = preact(w, feat)
    h = np.maximum(z, 0)
    return h @ w["9.weight"].T + w["9.bias"], h, z


def rows_of(t, ep, s0=0, s1=10 ** 9):
    return np.flatnonzero((t["episode"] == ep) & (t["step"] >= s0) & (t["step"] <= s1))
