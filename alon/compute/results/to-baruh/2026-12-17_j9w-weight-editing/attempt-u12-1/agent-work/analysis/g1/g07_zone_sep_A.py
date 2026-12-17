"""Statistics only. Like g06, but the KEEP set is restricted to rows where an 'R+B' (release) push could do harm:
rows OUTSIDE the early stretch (x < 90 or x >= 236) whose try1 greedy action holds A (jump starts, A holds),
from both calls. TARGET = early-stretch rows (x 90-236, not stuck) whose greedy action holds A.
For each live unit: the fraction of TARGET rows whose pre-activation exceeds the KEEP maximum, and the KEEP
quantiles (a thresholded copy at t = KEEP max would never fire on a recorded A decision outside the stretch).
Usage: python work/analysis/g1/g07_zone_sep_A.py [XLO XHI]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

xlo = int(sys.argv[1]) if len(sys.argv) > 1 else 90
xhi = int(sys.argv[2]) if len(sys.argv) > 2 else 236
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
P, X, GA, ST, CALL = [], [], [], [], []
for call in (0, 1):
    res, tr = load_call(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    P.append(c["pre"]); X.append(tr["x_before"][r]); GA.append(HA[c["Q1"].argmax(1)]); ST.append(c["Q1"].max(1) < 5)
    CALL.append(np.full(len(r), call))
P = np.concatenate(P); X = np.concatenate(X); GA = np.concatenate(GA); ST = np.concatenate(ST)
T = (X >= xlo) & (X < xhi) & GA & ~ST
K = ~((X >= xlo) & (X < xhi)) & GA
print(f"target rows {T.sum()}, keep rows {K.sum()} (x window {xlo}-{xhi})")
out = []
for u in range(512):
    if P[:, u].max() <= 0:
        continue
    km = P[K, u].max()
    frac = (P[T, u] > km).mean()
    out.append((u, frac, km, np.quantile(P[K, u], 0.99), np.median(P[T, u]), P[T, u].max()))
out.sort(key=lambda t: -t[1])
print(" unit | frac target > keep max | keep max | keep q99 | target median | target max")
for t in out[:20]:
    print(f" {t[0]:4d} | {t[1]:.3f} | {t[2]:7.2f} | {t[3]:7.2f} | {t[4]:7.2f} | {t[5]:7.2f}")
