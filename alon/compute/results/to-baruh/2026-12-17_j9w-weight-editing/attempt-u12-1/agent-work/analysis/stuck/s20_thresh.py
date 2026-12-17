"""Percentiles of unit activations per situation (to reason about a thresholded copy of a stuck unit).
Usage: python work/analysis/stuck/s20_thresh.py UNIT [UNIT ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, SITS  # noqa: E402

D = load(0)
H, lab, Q = D["H"], D["lab"], D["Q"]
for u in map(int, sys.argv[1:]):
    print(f"=== unit {u}: percentiles 1 5 10 50 90 95 99 max | RA deficit per unit above threshold T=6,7,8 (p95) for traps")
    for s in SITS:
        m = lab == s
        if not m.any():
            continue
        h = H[m, u]
        line = f"  {s:12s} {m.sum():5d} " + " ".join(f"{np.percentile(h, p):5.1f}" for p in [1, 5, 10, 50, 90, 95, 99]) + f" {h.max():5.1f}"
        if s in ("P2TOP", "EDGE812", "GAP23", "P3BASE", "P4BASE"):
            dfc = Q[m].max(1) - Q[m, 2]
            parts = []
            for T in (6, 7, 8):
                act = np.maximum(h - T, 0)
                need = np.where(dfc <= 0, 0, dfc / np.maximum(act, 1e-6))
                parts.append(f"T{T}: p95 {np.percentile(need, 95):.2f} p99 {np.percentile(need, 99):.2f} zero-act {np.mean(act <= 0):.2f}")
            line += " | " + " ; ".join(parts)
        print(line)
