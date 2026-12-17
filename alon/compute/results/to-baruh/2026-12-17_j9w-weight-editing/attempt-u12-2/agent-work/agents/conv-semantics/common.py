"""Shared loading + labels for conv-semantics analysis (read-only use of trace / cache / base.npz)."""
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ME = Path(__file__).resolve().parent
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
PIPES = [(448, 2), (608, 3), (736, 4), (912, 4)]  # (left edge level x, height in tiles)


def load(feat=True):
    t = dict(np.load(ROOT / "log" / "calls" / "000" / "trace.npz"))
    d = {k: t[k] for k in t}
    if feat:
        c = np.load(ROOT / "work" / "cache" / "feat000.npz")
        d["feat"] = c["feat"]
        d["exact"] = c["exact"]
        d["idx"] = c["idx"]
    w = dict(np.load(ROOT / "base.npz"))
    d["W7"], d["b7"], d["W9"], d["b9"] = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
    add_labels(d)
    return d


def add_labels(d):
    ep, x = d["episode"], d["x_before"].astype(np.int64)
    N = len(ep)
    cam = np.zeros(N, np.int64)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        cam[m] = np.maximum.accumulate(np.maximum(x[m] - 112, 0))
    d["cam_model"] = cam
    fix = ME / "camfix.npz"
    if fix.exists():                       # landmark-corrected camera (pipe rims), see camfix.py
        cam = np.load(fix)["cam"]
    d["cam"] = cam
    d["sx"] = x - cam                      # Mario screen x (left edge), 0..~120
    d["pcol"] = d["sx"] * 84.0 / 256.0      # picture column of Mario's left edge
    # distance from Mario's right side (x+13) to the next pipe left edge (positive = pipe ahead)
    dist = np.full(N, 9999, np.int64)
    ph = np.zeros(N, np.int64)
    for px, h in PIPES[::-1]:
        dd = px - (x + 13)
        m = (dd >= -4)  # pipe not yet passed (allow touching)
        dist = np.where(m, dd, dist)
        ph = np.where(m, h, ph)
    d["pipe_dist"] = dist
    d["pipe_h"] = ph
    # previous x in episode (for motion labels)
    first = np.zeros(N, np.int64)
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        first[m] = m[0]
    d["first"] = first
    prev = np.maximum(np.arange(N) - 1, first)
    prev3 = np.maximum(np.arange(N) - 3, first)
    d["dx1"] = x - x[prev]
    d["dx3"] = x - x[prev3]
    if "picture" in d and "idx" in d:
        pass


def frame_diff(d):
    """mean |newest - oldest| over the 4-frame stack, rows 16..83 (no HUD)."""
    pic = d["picture"]
    idx = d["idx"]
    a = pic[idx[:, 3], 16:].astype(np.int16)
    b = pic[idx[:, 0], 16:].astype(np.int16)
    diff = np.abs(a - b)
    return diff.mean((1, 2)), diff.max((1, 2)), (diff > 20).sum((1, 2))


def qcalc(feat, W7, b7, W9, b9, bs=2048):
    N = feat.shape[0]
    H = np.zeros((N, W7.shape[0]), np.float32)
    for s in range(0, N, bs):
        f = feat[s:s + bs].astype(np.float32)
        H[s:s + bs] = np.maximum(f @ W7.T + b7, 0)
    Q = H @ W9.T + b9
    return H, Q
