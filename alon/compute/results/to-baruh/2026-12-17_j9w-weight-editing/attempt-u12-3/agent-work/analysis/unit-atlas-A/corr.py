"""Pairwise correlations among the assigned units, and within-regime correlates (analysis only)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace, load_weights  # noqa: E402

UNITS = [148, 432, 137, 244, 486, 267, 280, 102, 234, 248, 162, 447, 307, 273, 258, 181, 448, 70, 382, 399, 17, 122, 159]
HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
W9 = w["9.weight"]
h = t["hidden"].astype(np.float32)
q = t["q"].astype(np.float32)
qmax = q.max(1)
ep = t["episode"].astype(int)
x = t["x_before"].astype(int)
act = t["action"].astype(int)
n = len(ep)
prev = np.full(n, -1)
nxt = np.full(n, -1)
for e in np.unique(ep):
    rr = np.flatnonzero(ep == e)
    prev[rr[1:]] = rr[:-1]
    nxt[rr[:-1]] = rr[1:]
dxp = np.where(prev >= 0, x - x[np.maximum(prev, 0)], 0)
dxn = np.where(nxt >= 0, x[np.maximum(nxt, 0)] - x, 0)
curA = HAS_A[act]
holdA = np.zeros(n, int)
for i in range(n):
    if curA[i]:
        holdA[i] = 1 + (holdA[prev[i]] if prev[i] >= 0 else 0)
# decisions since the last A press started (a 'fresh' press = A now, no A before)
since_press = np.full(n, 99)
for i in range(n):
    p = prev[i]
    fresh = curA[i] and (p < 0 or not curA[p])
    if fresh:
        since_press[i] = 0
    elif p >= 0:
        since_press[i] = min(99, since_press[p] + 1)
high = qmax > 50
low = qmax <= 5
H = h[:, UNITS]
np.set_printoptions(precision=2, suppress=True, linewidth=250)


def cmat(mask, title):
    X = H[mask]
    sd = X.std(0)
    ok = sd > 0
    C = np.full((len(UNITS), len(UNITS)), np.nan)
    C[np.ix_(ok, ok)] = np.corrcoef(X[:, ok].T)
    print(f"\n{title} (n={mask.sum()})")
    print("      " + " ".join(f"{u:5d}" for u in UNITS))
    for i, u in enumerate(UNITS):
        print(f"{u:5d} " + " ".join("   . " if np.isnan(C[i, j]) else f"{C[i, j]:5.2f}" for j in range(len(UNITS))))
    return C


cmat(np.ones(n, bool), "correlation, all rows")
cmat(high, "correlation, HIGH rows")
cmat(low, "correlation, LOW rows")

print("\nWithin HIGH rows: correlation of activation with Qmax, x, dx(prev->now), dx(now->next), holdA, since_press<=6, curA")
for u in UNITS:
    hu = h[high, u]
    if hu.std() == 0:
        print(f"{u:4d} constant in HIGH")
        continue
    vals = []
    for v in (qmax[high], x[high], dxp[high], dxn[high], holdA[high], (since_press[high] <= 6).astype(float), curA[high].astype(float)):
        vals.append(np.corrcoef(hu, v)[0, 1])
    print(f"{u:4d} " + " ".join(f"{v:+.2f}" for v in vals) + f"   frac active in HIGH {np.mean(hu > 0):.2f}")
print("\nWithin LOW rows: correlation with x, dx(prev->now), holdA, curA")
for u in UNITS:
    hu = h[low, u]
    if hu.std() == 0:
        print(f"{u:4d} constant in LOW")
        continue
    vals = [np.corrcoef(hu, v)[0, 1] for v in (x[low], dxp[low], holdA[low], curA[low].astype(float))]
    print(f"{u:4d} " + " ".join(f"{v:+.2f}" for v in vals) + f"   frac active in LOW {np.mean(hu > 0):.2f}")
# margin between best and second-best Q (how easily a small contribution flips the decision)
qs = np.sort(q, 1)
marg = qs[:, -1] - qs[:, -2]
print("\nQ margin best-second: LOW median %.3f p25 %.3f | HIGH median %.3f p25 %.3f" % (
    np.median(marg[low]), np.percentile(marg[low], 25), np.median(marg[high]), np.percentile(marg[high], 25)))
# HIGH family: sum of value contributions
fam = [267, 280, 102, 234, 248, 162, 447]
v = (h[:, fam] * W9[:, fam].mean(0)).sum(1)
print("HIGH family (267,280,102,234,248,162,447) common-mode value contribution: HIGH mean %.2f, LOW mean %.2f" % (v[high].mean(), v[low].mean()))
cen = W9[:, fam] - W9[:, fam].mean(0)
c = h[:, fam] @ cen.T
print("HIGH family summed centered contribution per action, mean over HIGH rows:",
      {NAMES[a]: round(float(c[high, a].mean()), 2) for a in range(12)})
