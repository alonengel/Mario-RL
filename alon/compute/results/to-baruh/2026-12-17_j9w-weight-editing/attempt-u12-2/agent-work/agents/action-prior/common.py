"""Shared loading helpers for the action-prior analysis."""
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
RIGHT = np.array([1, 2, 3, 4])
NONRIGHT = np.array([0, 5, 6, 7, 8, 9, 10, 11])
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
HAS_B = np.array([0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0], bool)
LEFT = np.array([6, 7, 8, 9])


def load_trace(call=0):
    t = np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")
    return {k: t[k] for k in t.files}


def load_w(path=None):
    return dict(np.load(path or (ROOT / "base.npz")))


def load_feat(call=0):
    z = np.load(ROOT / "work" / "cache" / f"feat{call:03d}.npz")
    return z["feat"], z["exact"], z["idx"]


def q_from_feat(feat, w, chunk=2048):
    """Exact recompute: hidden = relu(feat @ W7.T + b7), Q = hidden @ W9.T + b9 (float32)."""
    W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
    N = feat.shape[0]
    Q = np.zeros((N, 12), np.float32)
    Hs = np.zeros((N, W7.shape[0]), np.float32)
    for s in range(0, N, chunk):
        f = feat[s:s + chunk].astype(np.float32)
        h = np.maximum(f @ W7.T + b7, 0)
        Hs[s:s + chunk] = h
        Q[s:s + chunk] = h @ W9.T + b9
    return Q, Hs


def category(maxq):
    """0 = stuck (<5), 1 = intermediate (5..40), 2 = normal (>40)"""
    c = np.ones(len(maxq), int)
    c[maxq < 5] = 0
    c[maxq > 40] = 2
    return c


CATN = ["stuck(<5)", "interm(5-40)", "normal(>40)"]


def margin(q):
    return q[:, NONRIGHT].max(1) - q[:, RIGHT].max(1)
