"""Statistics only. Start-screen family M (17 298 397 510 421 37 370 307 213 382 329 486) and a few other early-stretch
candidates (20 181 89): activation at the policy hop starts (x 90-236), on early ground rows, and the maximum over rows
whose greedy action holds A elsewhere (x >= 236 or x < 90) in both calls, plus the fraction of hop starts where the
unit exceeds that maximum (a thresholded copy at that level would leave every other A decision untouched).
Usage: python work/analysis/g1/g17_family_M.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, HA  # noqa: E402

U = [17, 298, 397, 510, 421, 37, 370, 307, 213, 382, 329, 486, 20, 181, 89]
P, X, G, GA, AP, RND, ST = [], [], [], [], [], [], []
for call in (0, 1):
    d = load_call_data(call)
    P.append(d["pre"]); X.append(d["x_before"]); G.append(d["on_ground"].astype(bool)); GA.append(HA[d["g1"]])
    AP.append(d["a_held_prev"]); RND.append(d["random"].astype(bool)); ST.append(d["Q1"].max(1) < 5)
P, X, G, GA, AP, RND, ST = (np.concatenate(v) for v in (P, X, G, GA, AP, RND, ST))
hop = (X >= 90) & (X < 236) & G & (AP == 0) & GA & ~RND & ~ST
early_g = (X >= 90) & (X < 236) & G & ~ST
other_A = GA & ~((X >= 90) & (X < 236))
print(f"hop starts {hop.sum()} (both calls; call-1 copies included), early ground rows {early_g.sum()}, other greedy-A rows {other_A.sum()}")
print(" unit | hop starts: mean  min  max | early ground median | other-A rows: q99  max | frac hop > other max")
for u in U:
    p = P[:, u]
    print(f" {u:4d} | {p[hop].mean():7.2f} {p[hop].min():7.2f} {p[hop].max():7.2f} | {np.median(p[early_g]):7.2f} |"
          f" {np.quantile(p[other_A], 0.99):7.2f} {p[other_A].max():7.2f} | {(p[hop] > p[other_A].max()).mean():.2f}")
