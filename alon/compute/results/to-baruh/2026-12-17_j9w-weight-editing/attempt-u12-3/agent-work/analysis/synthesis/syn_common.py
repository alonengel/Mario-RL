"""Synthesis helpers (offline only; no game play). Loads the baseline trace plus analyst outputs (read-only)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
sys.path.insert(0, str(ROOT))

from common import NAMES, load_trace, load_weights, stack_index  # noqa: E402

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
TWIN = {2: 1, 4: 3, 5: 0, 7: 6, 9: 8}   # A-action -> same action without A
PH = {0: "G", 1: "U", 2: "D", 3: "apex", 4: "?"}


def load():
    t, res = load_trace(0)
    w = load_weights(ROOT / "base.npz")
    z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
    rows, q, h = z["rows"], z["q"].astype(np.float64), z["h"].astype(np.float64)
    n = len(t["episode"])
    ep = t["episode"].astype(int)
    _, valid, pos = stack_index(t)
    act = t["action"].astype(int)
    prev = np.full(n, -1)
    same = np.r_[False, ep[1:] == ep[:-1]]
    prev[same] = act[:-1][same[1:]]
    lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
    sub = np.load(ROOT / "work/analysis/low-regime/sub.npy", allow_pickle=True)
    geo = np.load(ROOT / "work/analysis/low-regime/geometry.npz")
    loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
    runmax = np.zeros(n, int)
    eplen = np.zeros(n, int)
    for r in res["episodes"]:
        rr = np.flatnonzero(ep == r["episode"])
        runmax[rr] = np.maximum.accumulate(t["x_before"][rr])
        eplen[rr] = len(rr)
    d = dict(t=t, res=res, w=w, rows=rows, q=q, h=h, n=n, ep=ep, pos=pos, act=act, prev=prev,
             x=t["x_before"].astype(int), rnd=t["random"].astype(bool), qrec=t["q"].astype(np.float64),
             phase=lab["phase"], land=lab["land"], feet=lab["f"], sub=sub, d3=geo["d3"], mx=geo["mx"],
             m=loc["m"], runmax=runmax, eplen=eplen)
    return d


def q_with(d, W9, b9):
    """Q for the rebuilt rows (d['rows']) with new output weights (hidden unchanged)."""
    return d["h"] @ W9.T.astype(np.float64) + b9.astype(np.float64)


def regime_of(qmax):
    return np.where(qmax <= 5, "LOW", np.where(qmax <= 50, "MID", "HIGH"))
