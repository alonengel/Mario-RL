"""Statistics only (mirror of g07): a negated thresholded copy relu(c - pre_u) fires where unit u is LOW. For the early
stretch targets (hop starts and early-air A holds, x 90-236), list the units whose pre-activation at the target rows lies
BELOW the minimum over all other greedy-A rows (both calls), i.e. relu(min_other - pre_u) would be 0 on every other A
decision and positive on those target rows.
Usage: python work/analysis/g1/g19_low_sep.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, HA  # noqa: E402

P, X, G, GA, AP, RND, ST = [], [], [], [], [], [], []
for call in (0, 1):
    d = load_call_data(call)
    P.append(d["pre"]); X.append(d["x_before"]); G.append(d["on_ground"].astype(bool)); GA.append(HA[d["g1"]])
    AP.append(d["a_held_prev"]); RND.append(d["random"].astype(bool)); ST.append(d["Q1"].max(1) < 5)
P, X, G, GA, AP, RND, ST = (np.concatenate(v) for v in (P, X, G, GA, AP, RND, ST))
early = (X >= 90) & (X < 236)
targets = {"hop starts": early & G & (AP == 0) & GA & ~RND & ~ST, "early A (all)": early & GA & ~ST}
other = GA & ~early
for name, T in targets.items():
    out = []
    for u in range(512):
        if P[:, u].max() <= 0:
            continue
        mn = P[other, u].min()
        frac = (P[T, u] < mn).mean()
        out.append((u, frac, mn, np.quantile(P[other, u], 0.01), np.median(P[T, u])))
    out.sort(key=lambda r: -r[1])
    print(f"{name}: {T.sum()} rows; other greedy-A rows {other.sum()}")
    print("  unit | frac target < other min | other min | other q01 | target median")
    for r in out[:8]:
        print(f"  {r[0]:4d} | {r[1]:.3f} | {r[2]:8.2f} | {r[3]:8.2f} | {r[4]:8.2f}")
