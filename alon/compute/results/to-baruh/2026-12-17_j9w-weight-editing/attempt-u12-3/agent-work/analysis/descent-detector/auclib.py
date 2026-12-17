"""Shared loaders and a vectorized tie-aware rank AUC (statistics only, no fitting)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace, load_weights  # noqa: E402,F401

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
TWIN = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}
BANDS = [(16, 24), (24, 32), (32, 40), (40, 48), (48, 56), (56, 64), (64, 72), (72, 90)]


def load0():
    """Everything for call 000 rebuilt rows: dict with feat (float32), phase, land, y, top, m, qmax, ep, x, act, rows."""
    t, res = load_trace(0)
    z = np.load(ROOT / "work/cache/feat_000.npz")
    rows = z["rows"]
    lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
    loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
    d = dict(rows=rows, feat=z["feat"].astype(np.float32), phase=lab["phase"][rows], land=lab["land"][rows],
             y=loc["y"][rows], top=loc["top"][rows], m=loc["m"][rows], q=t["q"][rows].astype(np.float64),
             ep=t["episode"][rows], step=t["step"][rows], x=t["x_before"][rows], act=t["action"][rows],
             rnd=t["random"][rows], hid=t["hidden"][rows].astype(np.float32))
    d["qmax"] = d["q"].max(1)
    return d, t


def avg_ranks(X):
    """Average ranks (1-based, ties averaged) along axis 0 for every column of X (n, F)."""
    n, F = X.shape
    order = np.argsort(X, axis=0, kind="mergesort")
    sx = np.take_along_axis(X, order, axis=0)
    idx = np.arange(n)[:, None]
    new = np.ones_like(sx, dtype=bool)
    new[1:] = sx[1:] != sx[:-1]
    start = np.maximum.accumulate(np.where(new, idx, 0), axis=0)
    end_flag = np.ones_like(sx, dtype=bool)
    end_flag[:-1] = sx[1:] != sx[:-1]
    endv = np.where(end_flag, idx, n)
    end = np.minimum.accumulate(endv[::-1], axis=0)[::-1]
    r_sorted = (start + end) / 2.0 + 1.0
    r = np.empty_like(r_sorted)
    np.put_along_axis(r, order, r_sorted, axis=0)
    return r


def auc(A, B):
    """Rank AUC P(a > b) + 0.5 P(a = b) for every column; A (nA, F), B (nB, F)."""
    nA, nB = len(A), len(B)
    if nA == 0 or nB == 0:
        return np.full(A.shape[1], np.nan)
    r = avg_ranks(np.concatenate([A, B]))
    return (r[:nA].sum(0) - nA * (nA + 1) / 2.0) / (nA * nB)


def fidx(c, r, k):
    return c * 49 + r * 7 + k
