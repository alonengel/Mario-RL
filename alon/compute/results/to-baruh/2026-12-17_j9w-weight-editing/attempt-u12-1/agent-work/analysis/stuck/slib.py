"""Shared helpers for the stuck analysis (offline only).
- load(): trace, cached exact base H/Q for valid rows, state table restricted to valid rows, situation labels
- situation labels per valid row (using BASE qmax):
    P2TOP   x 609-640, q<5      (on/above the pipe-2 top at the left screen edge, incl. hops)
    GAP23   x 641-714, q<5      (ground between pipes 2 and 3)
    P3BASE  x 715-724, q<5      (pipe-3 base)
    EDGE812 x 800-859, q<5      (left screen edge region between pipes 3 and 4)
    P4BASE  x 860-900, q<5      (pipe-4 base)
    GAP12   x 480-600, q<8      (between pipes 1 and 2 after being blocked by pipe 2)
    STUCK_OTHER q<5 elsewhere
    APP_P2  x 500-600, q>=8     (approach / jump over pipe 2)
    APP_P3  x 640-724, q>=5     (approach / jump over pipe 3)
    APP_P4  x 840-911, q>=5     (approach / jump over pipe 4)
    NORMAL  everything else
- qnew(W9, b9, H): Q for edited 9.* (exact given exact H)
- forward_rows(weights, rows): exact Q, H for edited 7.* via util.qh
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, obs_for, qh, NAMES  # noqa: E402,F401

SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
HOLDS_A = np.isin(np.arange(12), [2, 4, 5, 7, 9])
HOLDS_R = np.isin(np.arange(12), [1, 2, 3, 4])
HOLDS_L = np.isin(np.arange(12), [6, 7, 8, 9])
SITS = ["P2TOP", "GAP23", "P3BASE", "EDGE812", "P4BASE", "GAP12", "STUCK_OTHER", "APP_P2", "APP_P3", "APP_P4", "NORMAL"]


def load(call=0):
    res, tr = load_call(call)
    c = np.load(HERE / f"cache_{call:03d}.npz")
    rows, H, Q = c["rows"], c["H"].astype(np.float64), c["Q"].astype(np.float64)
    z = {k: v[rows] for k, v in np.load(HERE.parent / "state" / f"state_{call:03d}.npz").items()}
    xb = tr["x_before"][rows]
    qm = Q.max(1)
    lab = np.full(len(rows), "NORMAL", dtype=object)
    lab[(qm >= 5) & (xb >= 840) & (xb <= 911)] = "APP_P4"
    lab[(qm >= 5) & (xb >= 640) & (xb <= 724)] = "APP_P3"
    lab[(qm >= 8) & (xb >= 500) & (xb <= 600)] = "APP_P2"
    lab[qm < 5] = "STUCK_OTHER"
    lab[(qm < 8) & (xb >= 480) & (xb <= 600)] = "GAP12"
    lab[(qm < 5) & (xb >= 860) & (xb <= 900)] = "P4BASE"
    lab[(qm < 5) & (xb >= 800) & (xb <= 859)] = "EDGE812"
    lab[(qm < 5) & (xb >= 715) & (xb <= 724)] = "P3BASE"
    lab[(qm < 5) & (xb >= 641) & (xb <= 714)] = "GAP23"
    lab[(qm < 5) & (xb >= 609) & (xb <= 640)] = "P2TOP"
    return dict(res=res, tr=tr, rows=rows, H=H, Q=Q, z=z, lab=lab, xb=xb, ep=tr["episode"][rows], st=tr["step"][rows])


def qnew(W9, b9, H):
    return H @ W9.astype(np.float64).T + b9.astype(np.float64)


def forward_rows(weights, tr, rows):
    Q, H = qh(weights, obs_for(tr, rows))
    return Q.astype(np.float64), H.astype(np.float64)
