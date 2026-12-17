"""The hop loops at the left screen edge in the 5 time-out games: action mix, Q level, fraction of fresh presses,
and how close an R-action came to winning. python work/analysis/pipe-zone/loops.py"""
import numpy as np

from pz import HAS_A, HAS_L, HAS_R, NAMES, load_trace

t, res = load_trace(0)
Q, X, A, R, E = t["q"], t["x_before"], t["action"], t["random"], t["episode"]
for e, xmax, p_from in ((3, 616, 103), (4, 616, 104), (15, 616, 104), (28, 616, 110), (24, 822, 288), (5, 822, 222)):
    rows = np.flatnonzero(E == e)
    sel = rows[p_from:]
    sel = sel[X[sel] <= xmax]
    pol = sel[~R[sel]]
    a = A[pol]
    q = Q[pol]
    bestR = q[:, [1, 2, 3, 4]].max(1)
    gapR = q.max(1) - bestR
    fresh = sum(1 for i in pol if HAS_A[A[i]] and not HAS_A[A[i - 1]])
    hist = {NAMES[k]: int((a == k).sum()) for k in range(12) if (a == k).any()}
    print(f"ep {e:2d}: {len(sel)} decisions at x<={xmax} from pos {p_from}; policy {len(pol)}; Qmax median {np.median(q.max(1)):.2f}; "
          f"A-actions {HAS_A[a].mean():.2f} L-actions {HAS_L[a].mean():.2f} R-actions {HAS_R[a].mean():.3f}; fresh presses {fresh}; "
          f"gap best-R to max: median {np.median(gapR):.2f} p10 {np.percentile(gapR, 10):.2f}")
    print("      actions:", hist)
