"""How much would a 9.weight change on one unit's column have to be for action a to become the argmax? (diagnostic statistic)
Usage: python work/analysis/stuck/s10_need.py
For unit u and action a: per row with h_u > 0, need = (qmax - Q[a]) / h_u (0 if a is already the argmax).
Prints percentiles of `need` in stuck situations and in non-stuck rows (where a flip would be collateral)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

res, tr = load_call(0)
c = np.load(HERE / "cache_000.npz")
rows, H, Q = c["rows"], c["H"].astype(np.float64), c["Q"].astype(np.float64)
z = {k: v[rows] for k, v in np.load(HERE.parent / "state" / "state_000.npz").items()}
xb = tr["x_before"][rows]
qmax = Q.max(1)
sit = {
    "P2TOP(609-640,q<5)": (xb >= 609) & (xb <= 640) & (qmax < 5),
    "GAP23(641-714,q<5)": (xb >= 641) & (xb <= 714) & (qmax < 5),
    "P3BASE(715-724,q<5)": (xb >= 715) & (xb <= 724) & (qmax < 5),
    "EDGE(800-860,q<5)": (xb >= 800) & (xb < 860) & (qmax < 5),
    "P4(860-900,q<5)": (xb >= 860) & (xb <= 900) & (qmax < 5),
    "GAP12(480-600,q<8)": (xb >= 480) & (xb <= 600) & (qmax < 8),
    "nonstuck q>=8": qmax >= 8,
    "nonstuck q>=8 & x<600": (qmax >= 8) & (xb < 600),
}
pcts = [5, 25, 50, 75, 95, 99]
for u in [349, 367, 322]:
    for a, an in [(2, "RA"), (4, "RAB"), (3, "RB")]:
        print(f"--- unit {u}, action {an}: need = (qmax - Q[{an}]) / h_{u}")
        for k, m in sit.items():
            h = H[m, u]
            gap = qmax[m] - Q[m, a]
            act = h > 0.5
            need = np.where(gap <= 0, 0.0, gap / np.maximum(h, 1e-6))
            if k.startswith("nonstuck"):
                # collateral: rows where a is not argmax and h>0.5; show how many would flip at a few deltas
                cand = act & (gap > 0)
                flips = {d: int((cand & (need <= d)).sum()) for d in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]}
                print(f"   {k:28s} n {m.sum():5d} h>0.5: {act.sum():5d}  flips to {an} at delta: {flips}")
            else:
                nd = need[act]
                print(f"   {k:28s} n {m.sum():5d} h>0.5: {act.sum():5d} mean h {h.mean():5.1f} | need pct {pcts}: "
                      + " ".join(f"{np.percentile(nd, p):.3f}" for p in pcts) + f" | already argmax {np.mean(gap <= 0):.2f}")
